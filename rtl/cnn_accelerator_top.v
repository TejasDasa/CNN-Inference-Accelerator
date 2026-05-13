// =============================================================================
// cnn_accelerator_top.v — INT8 CNN Inference Accelerator Top Module
// =============================================================================
// Target: Digilent Cora Z7 (Zynq-7000 SoC, Artix-7 FPGA fabric)
//
// PS-PL Connectivity:
//   PS M_AXI_GP0 -> s_axi_ctrl  (AXI4-Lite, 32-bit, CSR access)
//   PL m_axi_ddr  -> PS S_AXI_HP0 (AXI4, 64-bit, DDR bulk transfer)
//
// Internal architecture:
//   ┌────────────────────────────────────────────────────────┐
//   │  axi_lite_slave  (CSR)                                 │
//   │       │                                                │
//   │  dma_controller ─────────────────► axi4_master ──► DDR│
//   │       │                                                │
//   │  ┌────┴────────────────────────────┐                  │
//   │  │  weight_bram  feature_bram(IFM) bias_bram  ofm_bram│
//   │  └────────────────────────────────┘                   │
//   │       │                                                │
//   │  conv_engine ──► relu_requant ──► ofm_bram            │
//   └────────────────────────────────────────────────────────┘
//
// Clock: single clock domain from PS (typically 100 MHz FCLK_CLK0)
// Reset: active-low, from PS FCLK_RESET0_N
// =============================================================================
module cnn_accelerator_top #(
    parameter IFM_DEPTH  = 16384,   // 16 KB IFM BRAM
    parameter WGT_DEPTH  = 32768,   // 32 KB Weight BRAM
    parameter OFM_DEPTH  = 16384,   // 16 KB OFM BRAM
    parameter BIAS_DEPTH = 256,     // 256 x INT32 bias entries

    parameter IFM_AW     = 14,
    parameter WGT_AW     = 15,
    parameter OFM_AW     = 14,
    parameter BIAS_AW    = 8
)(
    input  wire        clk,
    input  wire        rst_n,

    // ----------------------------------------------------------------
    // AXI4-Lite slave (PS M_AXI_GP0)
    // ----------------------------------------------------------------
    input  wire [7:0]  s_axi_awaddr,
    input  wire        s_axi_awvalid,
    output wire        s_axi_awready,
    input  wire [31:0] s_axi_wdata,
    input  wire [3:0]  s_axi_wstrb,
    input  wire        s_axi_wvalid,
    output wire        s_axi_wready,
    output wire [1:0]  s_axi_bresp,
    output wire        s_axi_bvalid,
    input  wire        s_axi_bready,
    input  wire [7:0]  s_axi_araddr,
    input  wire        s_axi_arvalid,
    output wire        s_axi_arready,
    output wire [31:0] s_axi_rdata,
    output wire [1:0]  s_axi_rresp,
    output wire        s_axi_rvalid,
    input  wire        s_axi_rready,

    // ----------------------------------------------------------------
    // AXI4 master (-> PS S_AXI_HP0, 64-bit DDR access)
    // ----------------------------------------------------------------
    output wire [5:0]  m_axi_arid,
    output wire [31:0] m_axi_araddr,
    output wire [7:0]  m_axi_arlen,
    output wire [2:0]  m_axi_arsize,
    output wire [1:0]  m_axi_arburst,
    output wire        m_axi_arvalid,
    input  wire        m_axi_arready,
    input  wire [63:0] m_axi_rdata,
    input  wire [1:0]  m_axi_rresp,
    input  wire        m_axi_rlast,
    input  wire        m_axi_rvalid,
    output wire        m_axi_rready,

    output wire [5:0]  m_axi_awid,
    output wire [31:0] m_axi_awaddr,
    output wire [7:0]  m_axi_awlen,
    output wire [2:0]  m_axi_awsize,
    output wire [1:0]  m_axi_awburst,
    output wire        m_axi_awvalid,
    input  wire        m_axi_awready,
    output wire [63:0] m_axi_wdata,
    output wire [7:0]  m_axi_wstrb,
    output wire        m_axi_wlast,
    output wire        m_axi_wvalid,
    input  wire        m_axi_wready,
    input  wire [1:0]  m_axi_bresp,
    input  wire        m_axi_bvalid,
    output wire        m_axi_bready,

    // Optional: interrupt to PS
    output wire        irq_done
);

    // ================================================================
    // CSR wires from AXI-Lite slave
    // ================================================================
    wire        csr_start, csr_reset;
    wire [1:0]  csr_layer_type;
    wire [9:0]  csr_ifm_h, csr_ifm_w, csr_c_in;
    wire [9:0]  csr_ofm_h, csr_ofm_w, csr_c_out;
    wire [3:0]  csr_kern_h, csr_kern_w;
    wire [3:0]  csr_stride, csr_padding;
    wire [4:0]  csr_rshift;
    wire [7:0]  csr_out_zp;
    wire        csr_relu_en;
    wire [3:0]  csr_pool_size, csr_pool_stride;
    wire [31:0] csr_dma_ifm_src,  csr_dma_wgt_src;
    wire [31:0] csr_dma_bias_src, csr_dma_ofm_dst;
    wire [31:0] csr_dma_ifm_len,  csr_dma_wgt_len;
    wire [31:0] csr_dma_bias_len, csr_dma_ofm_len;
    wire        status_done, status_busy, status_error;

    // ================================================================
    // DMA controller <-> AXI4 master wires
    // ================================================================
    wire        dma_rd_start;
    wire [31:0] dma_rd_addr;
    wire [23:0] dma_rd_len;
    wire        dma_rd_done;
    wire [7:0]  dma_rd_data;
    wire        dma_rd_valid;
    wire        dma_rd_ready;

    wire        dma_wr_start;
    wire [31:0] dma_wr_addr;
    wire [23:0] dma_wr_len;
    wire        dma_wr_done;
    wire [7:0]  dma_wr_data;
    wire        dma_wr_valid;
    wire        dma_wr_ready;

    // ================================================================
    // BRAM interconnect wires
    // ================================================================
    // IFM BRAM
    wire [IFM_AW-1:0] ifm_addr_a, ifm_addr_b;
    wire        ifm_en_a, ifm_we_a, ifm_en_b, ifm_we_b;
    wire [7:0]  ifm_din_a, ifm_din_b;
    wire [7:0]  ifm_dout_a, ifm_dout_b;

    // WGT BRAM
    wire [WGT_AW-1:0] wgt_addr_a, wgt_addr_b;
    wire        wgt_en_a, wgt_we_a, wgt_en_b;
    wire [7:0]  wgt_din_a;
    wire [7:0]  wgt_dout_b;

    // OFM BRAM
    wire [OFM_AW-1:0] ofm_addr_a, ofm_addr_b;
    wire        ofm_en_a, ofm_en_b, ofm_we_b;
    wire [7:0]  ofm_dout_a, ofm_din_b;

    // BIAS BRAM
    wire [BIAS_AW-1:0] bias_addr_a, bias_addr_b;
    wire        bias_en_a, bias_we_a, bias_en_b;
    wire [31:0] bias_din_a;
    wire [31:0] bias_dout_b;

    // Conv engine BRAM ports
    wire [IFM_AW-1:0]  conv_ifm_addr;
    wire                conv_ifm_en;
    wire [WGT_AW-1:0]  conv_wgt_addr;
    wire                conv_wgt_en;
    wire [OFM_AW-1:0]  conv_ofm_addr;
    wire                conv_ofm_we;
    wire [7:0]          conv_ofm_din;
    wire [BIAS_AW-1:0] conv_bias_addr;
    wire                conv_bias_en;

    // DMA BRAM ports
    wire [IFM_AW-1:0]  dma_ifm_addr;
    wire                dma_ifm_en, dma_ifm_we;
    wire [7:0]          dma_ifm_din;
    wire [WGT_AW-1:0]  dma_wgt_addr;
    wire                dma_wgt_en, dma_wgt_we;
    wire [7:0]          dma_wgt_din;
    wire [BIAS_AW-1:0] dma_bias_addr;
    wire                dma_bias_en, dma_bias_we;
    wire [31:0]         dma_bias_din;
    wire [OFM_AW-1:0]  dma_ofm_addr;
    wire                dma_ofm_en;

    wire conv_start_w, conv_done_w;

    // ================================================================
    // Module instantiations
    // ================================================================

    // -- CSR / AXI-Lite Slave -----------------------------------------
    axi_lite_slave #(
        .C_S_AXI_ADDR_WIDTH(8),
        .C_S_AXI_DATA_WIDTH(32)
    ) u_csr (
        .S_AXI_ACLK    (clk),
        .S_AXI_ARESETN (rst_n),
        .S_AXI_AWADDR  (s_axi_awaddr),
        .S_AXI_AWVALID (s_axi_awvalid),
        .S_AXI_AWREADY (s_axi_awready),
        .S_AXI_WDATA   (s_axi_wdata),
        .S_AXI_WSTRB   (s_axi_wstrb),
        .S_AXI_WVALID  (s_axi_wvalid),
        .S_AXI_WREADY  (s_axi_wready),
        .S_AXI_BRESP   (s_axi_bresp),
        .S_AXI_BVALID  (s_axi_bvalid),
        .S_AXI_BREADY  (s_axi_bready),
        .S_AXI_ARADDR  (s_axi_araddr),
        .S_AXI_ARVALID (s_axi_arvalid),
        .S_AXI_ARREADY (s_axi_arready),
        .S_AXI_RDATA   (s_axi_rdata),
        .S_AXI_RRESP   (s_axi_rresp),
        .S_AXI_RVALID  (s_axi_rvalid),
        .S_AXI_RREADY  (s_axi_rready),
        // Outputs
        .ctrl_start    (csr_start),
        .ctrl_reset    (csr_reset),
        .layer_type    (csr_layer_type),
        .ifm_h         (csr_ifm_h),   .ifm_w    (csr_ifm_w),   .c_in  (csr_c_in),
        .ofm_h         (csr_ofm_h),   .ofm_w    (csr_ofm_w),   .c_out (csr_c_out),
        .kern_h        (csr_kern_h),  .kern_w   (csr_kern_w),
        .stride        (csr_stride),  .padding  (csr_padding),
        .rshift        (csr_rshift),  .out_zp   (csr_out_zp),
        .relu_en       (csr_relu_en),
        .pool_size     (csr_pool_size), .pool_stride(csr_pool_stride),
        .dma_ifm_src   (csr_dma_ifm_src),  .dma_wgt_src  (csr_dma_wgt_src),
        .dma_bias_src  (csr_dma_bias_src), .dma_ofm_dst  (csr_dma_ofm_dst),
        .dma_ifm_len   (csr_dma_ifm_len),  .dma_wgt_len  (csr_dma_wgt_len),
        .dma_bias_len  (csr_dma_bias_len), .dma_ofm_len  (csr_dma_ofm_len),
        // Inputs
        .status_done   (status_done),
        .status_busy   (status_busy),
        .status_error  (status_error)
    );

    // -- DMA Controller -----------------------------------------------
    dma_controller u_dma (
        .clk           (clk),
        .rst_n         (rst_n),
        .csr_start     (csr_start),
        .dma_ifm_src   (csr_dma_ifm_src),
        .dma_wgt_src   (csr_dma_wgt_src),
        .dma_bias_src  (csr_dma_bias_src),
        .dma_ofm_dst   (csr_dma_ofm_dst),
        .dma_ifm_len   (csr_dma_ifm_len),
        .dma_wgt_len   (csr_dma_wgt_len),
        .dma_bias_len  (csr_dma_bias_len),
        .dma_ofm_len   (csr_dma_ofm_len),
        .status_busy   (status_busy),
        .status_done   (status_done),
        .status_error  (status_error),
        // AXI read
        .axi_rd_start  (dma_rd_start),
        .axi_rd_addr   (dma_rd_addr),
        .axi_rd_len    (dma_rd_len),
        .axi_rd_done   (dma_rd_done),
        .axi_rd_data   (dma_rd_data),
        .axi_rd_valid  (dma_rd_valid),
        .axi_rd_ready  (dma_rd_ready),
        // AXI write
        .axi_wr_start  (dma_wr_start),
        .axi_wr_addr   (dma_wr_addr),
        .axi_wr_len    (dma_wr_len),
        .axi_wr_done   (dma_wr_done),
        .axi_wr_data   (dma_wr_data),
        .axi_wr_valid  (dma_wr_valid),
        .axi_wr_ready  (dma_wr_ready),
        // IFM BRAM
        .ifm_wr_addr   (dma_ifm_addr),
        .ifm_wr_en     (dma_ifm_en),
        .ifm_we        (dma_ifm_we),
        .ifm_din       (dma_ifm_din),
        // WGT BRAM
        .wgt_wr_addr   (dma_wgt_addr),
        .wgt_wr_en     (dma_wgt_en),
        .wgt_we        (dma_wgt_we),
        .wgt_din       (dma_wgt_din),
        // BIAS BRAM
        .bias_wr_addr  (dma_bias_addr),
        .bias_wr_en    (dma_bias_en),
        .bias_we       (dma_bias_we),
        .bias_din      (dma_bias_din),
        // OFM BRAM
        .ofm_rd_addr   (dma_ofm_addr),
        .ofm_rd_en     (dma_ofm_en),
        .ofm_dout      (ofm_dout_a),
        // Conv engine
        .conv_start    (conv_start_w),
        .conv_done     (conv_done_w)
    );

    // -- AXI4 Master --------------------------------------------------
    axi4_master #(
        .AXI_ADDR_W(32),
        .AXI_DATA_W(64),
        .AXI_ID_W(6),
        .MAX_BURST(256)
    ) u_axi_master (
        .clk          (clk),
        .rst_n        (rst_n),
        // Read
        .rd_start     (dma_rd_start),
        .rd_addr      (dma_rd_addr),
        .rd_byte_len  (dma_rd_len),
        .rd_done      (dma_rd_done),
        .rd_data      (dma_rd_data),
        .rd_valid     (dma_rd_valid),
        .rd_ready     (dma_rd_ready),
        // Write
        .wr_start     (dma_wr_start),
        .wr_addr      (dma_wr_addr),
        .wr_byte_len  (dma_wr_len),
        .wr_done      (dma_wr_done),
        .wr_data      (dma_wr_data),
        .wr_valid     (dma_wr_valid),
        .wr_ready     (dma_wr_ready),
        // AXI4 AR
        .M_AXI_ARID   (m_axi_arid),
        .M_AXI_ARADDR (m_axi_araddr),
        .M_AXI_ARLEN  (m_axi_arlen),
        .M_AXI_ARSIZE (m_axi_arsize),
        .M_AXI_ARBURST(m_axi_arburst),
        .M_AXI_ARVALID(m_axi_arvalid),
        .M_AXI_ARREADY(m_axi_arready),
        // AXI4 R
        .M_AXI_RDATA  (m_axi_rdata),
        .M_AXI_RRESP  (m_axi_rresp),
        .M_AXI_RLAST  (m_axi_rlast),
        .M_AXI_RVALID (m_axi_rvalid),
        .M_AXI_RREADY (m_axi_rready),
        // AXI4 AW
        .M_AXI_AWID   (m_axi_awid),
        .M_AXI_AWADDR (m_axi_awaddr),
        .M_AXI_AWLEN  (m_axi_awlen),
        .M_AXI_AWSIZE (m_axi_awsize),
        .M_AXI_AWBURST(m_axi_awburst),
        .M_AXI_AWVALID(m_axi_awvalid),
        .M_AXI_AWREADY(m_axi_awready),
        // AXI4 W
        .M_AXI_WDATA  (m_axi_wdata),
        .M_AXI_WSTRB  (m_axi_wstrb),
        .M_AXI_WLAST  (m_axi_wlast),
        .M_AXI_WVALID (m_axi_wvalid),
        .M_AXI_WREADY (m_axi_wready),
        // AXI4 B
        .M_AXI_BRESP  (m_axi_bresp),
        .M_AXI_BVALID (m_axi_bvalid),
        .M_AXI_BREADY (m_axi_bready)
    );

    // -- Convolution Engine -------------------------------------------
    conv_engine #(
        .N_PE      (8),
        .IFM_ABITS (IFM_AW),
        .WGT_ABITS (WGT_AW),
        .OFM_ABITS (OFM_AW)
    ) u_conv (
        .clk       (clk),
        .rst_n     (rst_n & ~csr_reset),
        .start     (conv_start_w),
        .done      (conv_done_w),
        .busy      (/* tied to status_busy via DMA */),
        .ifm_h     (csr_ifm_h),   .ifm_w  (csr_ifm_w),  .c_in   (csr_c_in),
        .ofm_h     (csr_ofm_h),   .ofm_w  (csr_ofm_w),  .c_out  (csr_c_out),
        .kern_h    (csr_kern_h),  .kern_w (csr_kern_w),
        .stride    (csr_stride),  .pad    (csr_padding),
        .rshift    (csr_rshift),  .out_zp ($signed(csr_out_zp)),
        .relu_en   (csr_relu_en),
        // IFM BRAM port B
        .ifm_addr  (conv_ifm_addr),
        .ifm_en    (conv_ifm_en),
        .ifm_dout  (ifm_dout_b),
        // WGT BRAM port B
        .wgt_addr  (conv_wgt_addr),
        .wgt_en    (conv_wgt_en),
        .wgt_dout  (wgt_dout_b),
        // OFM BRAM port B
        .ofm_addr  (conv_ofm_addr),
        .ofm_we    (conv_ofm_we),
        .ofm_din   (conv_ofm_din),
        // BIAS BRAM
        .bias_addr (conv_bias_addr),
        .bias_en   (conv_bias_en),
        .bias_dout (bias_dout_b)
    );

    // -- BRAMs --------------------------------------------------------
    feature_bram #(.DEPTH(IFM_DEPTH), .ADDR_WIDTH(IFM_AW)) u_ifm_bram (
        .clk_a  (clk), .en_a  (dma_ifm_en), .we_a  (dma_ifm_we),
        .addr_a (dma_ifm_addr), .din_a (dma_ifm_din), .dout_a(ifm_dout_a),
        .clk_b  (clk), .en_b  (conv_ifm_en), .we_b  (1'b0),
        .addr_b (conv_ifm_addr), .din_b (8'h0), .dout_b(ifm_dout_b)
    );

    weight_bram #(.DEPTH(WGT_DEPTH), .ADDR_WIDTH(WGT_AW)) u_wgt_bram (
        .clk_a  (clk), .en_a  (dma_wgt_en), .we_a  (dma_wgt_we),
        .addr_a (dma_wgt_addr), .din_a (dma_wgt_din),
        .clk_b  (clk), .en_b  (conv_wgt_en), .addr_b(conv_wgt_addr),
        .dout_b (wgt_dout_b)
    );

    feature_bram #(.DEPTH(OFM_DEPTH), .ADDR_WIDTH(OFM_AW)) u_ofm_bram (
        // Port A = DMA reads OFM out
        .clk_a  (clk), .en_a  (dma_ofm_en), .we_a  (1'b0),
        .addr_a (dma_ofm_addr), .din_a (8'h0), .dout_a(ofm_dout_a),
        // Port B = conv engine writes OFM
        .clk_b  (clk), .en_b  (conv_ofm_we), .we_b  (conv_ofm_we),
        .addr_b (conv_ofm_addr), .din_b (conv_ofm_din), .dout_b()
    );

    bias_bram #(.DEPTH(BIAS_DEPTH), .ADDR_WIDTH(BIAS_AW)) u_bias_bram (
        .clk  (clk),
        // Mux: DMA writes, conv reads — they don't overlap
        .en   (dma_bias_en | conv_bias_en),
        .we   (dma_bias_we),
        .addr (dma_bias_en ? dma_bias_addr : conv_bias_addr),
        .din  (dma_bias_din),
        .dout (bias_dout_b)
    );

    // Interrupt: goes high when done
    assign irq_done = status_done;

endmodule
