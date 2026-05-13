// =============================================================================
// axi_lite_slave.v — AXI4-Lite Slave: Control & Status Registers
// =============================================================================
// The ARM PS (M_AXI_GP0) writes layer configuration here and reads status.
//
// Register Map (word-addressed, byte offsets):
//   0x000  CTRL        [0]=start, [1]=soft_reset
//   0x004  STATUS      [0]=done,  [1]=busy, [2]=error (RO)
//   0x008  LAYER_TYPE  0=conv, 1=pool, 2=fc
//   0x00C  IFM_H       input feature map height
//   0x010  IFM_W       input feature map width
//   0x014  C_IN        input channels
//   0x018  OFM_H       output feature map height
//   0x01C  OFM_W       output feature map width
//   0x020  C_OUT       output channels / num filters
//   0x024  KERN_SZ     {kern_h[7:0], kern_w[7:0]}
//   0x028  STRIDE      convolution stride
//   0x02C  PADDING     zero-padding size
//   0x030  IFM_BADDR   IFM BRAM base offset (byte)
//   0x034  WGT_BADDR   Weight BRAM base offset (byte)
//   0x038  BIAS_BADDR  Bias BRAM base offset (byte-word)
//   0x03C  OFM_BADDR   OFM BRAM base offset (byte)
//   0x040  RSHIFT      requant right-shift [4:0]
//   0x044  OUT_ZP      output zero-point   [7:0] signed
//   0x048  RELU_EN     [0] = enable ReLU
//   0x04C  POOL_SIZE   pooling window size
//   0x050  POOL_STRIDE pooling stride
//   0x054  DMA_IFM_SRC DDR source address for IFM DMA
//   0x058  DMA_WGT_SRC DDR source address for weights DMA
//   0x05C  DMA_BIAS_SRC DDR source address for bias DMA
//   0x060  DMA_OFM_DST DDR destination address for OFM DMA
//   0x064  DMA_IFM_LEN number of bytes to transfer for IFM
//   0x068  DMA_WGT_LEN number of bytes to transfer for weights
//   0x06C  DMA_BIAS_LEN number of bytes to transfer for bias
//   0x070  DMA_OFM_LEN number of bytes to transfer for OFM
// =============================================================================
module axi_lite_slave #(
    parameter C_S_AXI_ADDR_WIDTH = 8,
    parameter C_S_AXI_DATA_WIDTH = 32
)(
    // AXI4-Lite slave signals
    input  wire                            S_AXI_ACLK,
    input  wire                            S_AXI_ARESETN,
    // Write address channel
    input  wire [C_S_AXI_ADDR_WIDTH-1:0]  S_AXI_AWADDR,
    input  wire                            S_AXI_AWVALID,
    output reg                             S_AXI_AWREADY,
    // Write data channel
    input  wire [C_S_AXI_DATA_WIDTH-1:0]  S_AXI_WDATA,
    input  wire [C_S_AXI_DATA_WIDTH/8-1:0] S_AXI_WSTRB,
    input  wire                            S_AXI_WVALID,
    output reg                             S_AXI_WREADY,
    // Write response channel
    output reg  [1:0]                      S_AXI_BRESP,
    output reg                             S_AXI_BVALID,
    input  wire                            S_AXI_BREADY,
    // Read address channel
    input  wire [C_S_AXI_ADDR_WIDTH-1:0]  S_AXI_ARADDR,
    input  wire                            S_AXI_ARVALID,
    output reg                             S_AXI_ARREADY,
    // Read data channel
    output reg  [C_S_AXI_DATA_WIDTH-1:0]  S_AXI_RDATA,
    output reg  [1:0]                      S_AXI_RRESP,
    output reg                             S_AXI_RVALID,
    input  wire                            S_AXI_RREADY,

    // Register outputs to accelerator logic
    output reg         ctrl_start,
    output reg         ctrl_reset,
    output reg  [1:0]  layer_type,
    output reg  [9:0]  ifm_h, ifm_w, c_in,
    output reg  [9:0]  ofm_h, ofm_w, c_out,
    output reg  [3:0]  kern_h, kern_w,
    output reg  [3:0]  stride, padding,
    output reg  [4:0]  rshift,
    output reg  [7:0]  out_zp,
    output reg         relu_en,
    output reg  [3:0]  pool_size, pool_stride,
    output reg  [31:0] dma_ifm_src,  dma_wgt_src,
    output reg  [31:0] dma_bias_src, dma_ofm_dst,
    output reg  [31:0] dma_ifm_len,  dma_wgt_len,
    output reg  [31:0] dma_bias_len, dma_ofm_len,

    // Status inputs from accelerator
    input  wire        status_done,
    input  wire        status_busy,
    input  wire        status_error
);

    // ------------------------------------------------------------------
    // Internal write-address and write-data latches
    // ------------------------------------------------------------------
    reg [C_S_AXI_ADDR_WIDTH-1:0] awaddr_lat;
    reg                           aw_active;
    reg [C_S_AXI_DATA_WIDTH-1:0] wdata_lat;
    reg [C_S_AXI_DATA_WIDTH/8-1:0] wstrb_lat;
    reg                           w_active;

    // ------------------------------------------------------------------
    // AW channel
    // ------------------------------------------------------------------
    always @(posedge S_AXI_ACLK or negedge S_AXI_ARESETN) begin
        if (!S_AXI_ARESETN) begin
            S_AXI_AWREADY <= 0;
            aw_active     <= 0;
        end else begin
            if (S_AXI_AWVALID && !aw_active) begin
                S_AXI_AWREADY <= 1;
                awaddr_lat    <= S_AXI_AWADDR;
                aw_active     <= 1;
            end else begin
                S_AXI_AWREADY <= 0;
                if (S_AXI_BVALID && S_AXI_BREADY)
                    aw_active <= 0;
            end
        end
    end

    // ------------------------------------------------------------------
    // W channel
    // ------------------------------------------------------------------
    always @(posedge S_AXI_ACLK or negedge S_AXI_ARESETN) begin
        if (!S_AXI_ARESETN) begin
            S_AXI_WREADY <= 0;
            w_active     <= 0;
        end else begin
            if (S_AXI_WVALID && !w_active) begin
                S_AXI_WREADY <= 1;
                wdata_lat    <= S_AXI_WDATA;
                wstrb_lat    <= S_AXI_WSTRB;
                w_active     <= 1;
            end else begin
                S_AXI_WREADY <= 0;
                if (S_AXI_BVALID && S_AXI_BREADY)
                    w_active <= 0;
            end
        end
    end

    // ------------------------------------------------------------------
    // B channel + register write
    // ------------------------------------------------------------------
    always @(posedge S_AXI_ACLK or negedge S_AXI_ARESETN) begin
        if (!S_AXI_ARESETN) begin
            S_AXI_BVALID  <= 0;
            S_AXI_BRESP   <= 2'b00;
            ctrl_start    <= 0;
            ctrl_reset    <= 0;
            layer_type    <= 0;
            ifm_h <= 0; ifm_w <= 0; c_in <= 0;
            ofm_h <= 0; ofm_w <= 0; c_out <= 0;
            kern_h <= 3; kern_w <= 3;
            stride <= 1; padding <= 0;
            rshift <= 0; out_zp <= 0; relu_en <= 1;
            pool_size <= 2; pool_stride <= 2;
            dma_ifm_src <= 0; dma_wgt_src <= 0;
            dma_bias_src <= 0; dma_ofm_dst <= 0;
            dma_ifm_len <= 0; dma_wgt_len <= 0;
            dma_bias_len <= 0; dma_ofm_len <= 0;
        end else begin
            // Auto-clear start pulse after 1 cycle
            ctrl_start <= 0;
            ctrl_reset <= 0;

            if (aw_active && w_active && !S_AXI_BVALID) begin
                S_AXI_BVALID <= 1;
                S_AXI_BRESP  <= 2'b00; // OKAY

                // Decode byte address (2 LSBs ignored for word align)
                case (awaddr_lat[7:2])
                    6'h00: begin ctrl_start <= wdata_lat[0]; ctrl_reset <= wdata_lat[1]; end
                    // 0x04 STATUS is read-only
                    6'h02: layer_type  <= wdata_lat[1:0];
                    6'h03: ifm_h       <= wdata_lat[9:0];
                    6'h04: ifm_w       <= wdata_lat[9:0];
                    6'h05: c_in        <= wdata_lat[9:0];
                    6'h06: ofm_h       <= wdata_lat[9:0];
                    6'h07: ofm_w       <= wdata_lat[9:0];
                    6'h08: c_out       <= wdata_lat[9:0];
                    6'h09: begin kern_h <= wdata_lat[11:8]; kern_w <= wdata_lat[3:0]; end
                    6'h0A: stride      <= wdata_lat[3:0];
                    6'h0B: padding     <= wdata_lat[3:0];
                    // 0x30..0x3C: BRAM offsets (unused in this version — DMA handles addressing)
                    6'h10: rshift      <= wdata_lat[4:0];
                    6'h11: out_zp      <= wdata_lat[7:0];
                    6'h12: relu_en     <= wdata_lat[0];
                    6'h13: pool_size   <= wdata_lat[3:0];
                    6'h14: pool_stride <= wdata_lat[3:0];
                    6'h15: dma_ifm_src  <= wdata_lat;
                    6'h16: dma_wgt_src  <= wdata_lat;
                    6'h17: dma_bias_src <= wdata_lat;
                    6'h18: dma_ofm_dst  <= wdata_lat;
                    6'h19: dma_ifm_len  <= wdata_lat;
                    6'h1A: dma_wgt_len  <= wdata_lat;
                    6'h1B: dma_bias_len <= wdata_lat;
                    6'h1C: dma_ofm_len  <= wdata_lat;
                    default: ;
                endcase
            end else if (S_AXI_BVALID && S_AXI_BREADY) begin
                S_AXI_BVALID <= 0;
            end
        end
    end

    // ------------------------------------------------------------------
    // AR channel
    // ------------------------------------------------------------------
    reg [C_S_AXI_ADDR_WIDTH-1:0] araddr_lat;

    always @(posedge S_AXI_ACLK or negedge S_AXI_ARESETN) begin
        if (!S_AXI_ARESETN) begin
            S_AXI_ARREADY <= 0;
        end else begin
            if (S_AXI_ARVALID && !S_AXI_ARREADY) begin
                S_AXI_ARREADY <= 1;
                araddr_lat    <= S_AXI_ARADDR;
            end else
                S_AXI_ARREADY <= 0;
        end
    end

    // ------------------------------------------------------------------
    // R channel
    // ------------------------------------------------------------------
    always @(posedge S_AXI_ACLK or negedge S_AXI_ARESETN) begin
        if (!S_AXI_ARESETN) begin
            S_AXI_RVALID <= 0;
            S_AXI_RDATA  <= 0;
            S_AXI_RRESP  <= 2'b00;
        end else begin
            if (S_AXI_ARREADY) begin
                S_AXI_RVALID <= 1;
                S_AXI_RRESP  <= 2'b00;
                case (araddr_lat[7:2])
                    6'h00: S_AXI_RDATA <= {30'b0, ctrl_reset, ctrl_start};
                    6'h01: S_AXI_RDATA <= {29'b0, status_error, status_busy, status_done};
                    6'h02: S_AXI_RDATA <= {30'b0, layer_type};
                    6'h03: S_AXI_RDATA <= {22'b0, ifm_h};
                    6'h04: S_AXI_RDATA <= {22'b0, ifm_w};
                    6'h05: S_AXI_RDATA <= {22'b0, c_in};
                    6'h06: S_AXI_RDATA <= {22'b0, ofm_h};
                    6'h07: S_AXI_RDATA <= {22'b0, ofm_w};
                    6'h08: S_AXI_RDATA <= {22'b0, c_out};
                    6'h09: S_AXI_RDATA <= {20'b0, kern_h, 4'b0, kern_w};
                    6'h0A: S_AXI_RDATA <= {28'b0, stride};
                    6'h0B: S_AXI_RDATA <= {28'b0, padding};
                    6'h10: S_AXI_RDATA <= {27'b0, rshift};
                    6'h11: S_AXI_RDATA <= {24'b0, out_zp};
                    6'h12: S_AXI_RDATA <= {31'b0, relu_en};
                    6'h15: S_AXI_RDATA <= dma_ifm_src;
                    6'h16: S_AXI_RDATA <= dma_wgt_src;
                    6'h17: S_AXI_RDATA <= dma_bias_src;
                    6'h18: S_AXI_RDATA <= dma_ofm_dst;
                    6'h19: S_AXI_RDATA <= dma_ifm_len;
                    6'h1A: S_AXI_RDATA <= dma_wgt_len;
                    6'h1B: S_AXI_RDATA <= dma_bias_len;
                    6'h1C: S_AXI_RDATA <= dma_ofm_len;
                    default: S_AXI_RDATA <= 32'hDEADBEEF;
                endcase
            end else if (S_AXI_RVALID && S_AXI_RREADY) begin
                S_AXI_RVALID <= 0;
            end
        end
    end

endmodule
