// =============================================================================
// dma_controller.v — DMA Controller: DDR <-> BRAM Data Mover
// =============================================================================
// Orchestrates three phases before compute, one after:
//   Phase 1: DDR -> IFM BRAM  (load input feature map tile)
//   Phase 2: DDR -> WGT BRAM  (load weights)
//   Phase 3: DDR -> BIAS BRAM (load biases, 4-byte words)
//   Compute:  assert start, wait for done
//   Phase 4: OFM BRAM -> DDR  (store output feature map tile)
//
// Driven by CSR signals from axi_lite_slave.
// Byte streams from/to axi4_master connect directly to BRAM write ports.
// =============================================================================
module dma_controller (
    input  wire        clk,
    input  wire        rst_n,

    // From CSR
    input  wire        csr_start,
    input  wire [31:0] dma_ifm_src,
    input  wire [31:0] dma_wgt_src,
    input  wire [31:0] dma_bias_src,
    input  wire [31:0] dma_ofm_dst,
    input  wire [31:0] dma_ifm_len,
    input  wire [31:0] dma_wgt_len,
    input  wire [31:0] dma_bias_len,
    input  wire [31:0] dma_ofm_len,

    // Status to CSR
    output reg         status_busy,
    output reg         status_done,
    output reg         status_error,

    // AXI4 master read interface
    output reg         axi_rd_start,
    output reg  [31:0] axi_rd_addr,
    output reg  [23:0] axi_rd_len,
    input  wire        axi_rd_done,
    input  wire [7:0]  axi_rd_data,
    input  wire        axi_rd_valid,
    output reg         axi_rd_ready,

    // AXI4 master write interface
    output reg         axi_wr_start,
    output reg  [31:0] axi_wr_addr,
    output reg  [23:0] axi_wr_len,
    input  wire        axi_wr_done,
    output reg  [7:0]  axi_wr_data,
    output reg         axi_wr_valid,
    input  wire        axi_wr_ready,

    // IFM BRAM write (Port A)
    output reg  [13:0] ifm_wr_addr,
    output reg         ifm_wr_en,
    output reg         ifm_we,
    output reg  [7:0]  ifm_din,

    // WGT BRAM write (Port A)
    output reg  [14:0] wgt_wr_addr,
    output reg         wgt_wr_en,
    output reg         wgt_we,
    output reg  [7:0]  wgt_din,

    // BIAS BRAM write
    output reg  [7:0]  bias_wr_addr,
    output reg         bias_wr_en,
    output reg         bias_we,
    output reg  [31:0] bias_din,

    // OFM BRAM read (Port A)
    output reg  [13:0] ofm_rd_addr,
    output reg         ofm_rd_en,
    input  wire [7:0]  ofm_dout,

    // Conv engine control
    output reg         conv_start,
    input  wire        conv_done
);

    localparam S_IDLE       = 4'd0;
    localparam S_LOAD_IFM   = 4'd1;
    localparam S_LOAD_WGT   = 4'd2;
    localparam S_LOAD_BIAS  = 4'd3;
    localparam S_COMPUTE    = 4'd4;
    localparam S_SAVE_OFM   = 4'd5;
    localparam S_OFM_READ   = 4'd6;
    localparam S_DONE       = 4'd7;

    reg [3:0]  state;
    reg [31:0] byte_cnt;     // bytes transferred in current DMA
    reg [31:0] bias_byte_cnt;
    reg [1:0]  bias_pack_idx; // 0..3: byte index within 32-bit bias word
    reg [31:0] bias_word_buf;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state        <= S_IDLE;
            status_busy  <= 0;
            status_done  <= 0;
            status_error <= 0;
            conv_start   <= 0;
            axi_rd_start <= 0;
            axi_wr_start <= 0;
            axi_rd_ready <= 0;
            ifm_wr_en    <= 0; ifm_we <= 0;
            wgt_wr_en    <= 0; wgt_we <= 0;
            bias_wr_en   <= 0; bias_we <= 0;
            ofm_rd_en    <= 0;
            axi_wr_valid <= 0;
        end else begin
            // Default de-assert
            axi_rd_start <= 0;
            axi_wr_start <= 0;
            conv_start   <= 0;
            ifm_we       <= 0;
            wgt_we       <= 0;
            bias_we      <= 0;
            status_done  <= 0;

            case (state)
                // ----------------------------------------------------------
                S_IDLE: begin
                    status_busy <= 0;
                    if (csr_start) begin
                        status_busy  <= 1;
                        status_error <= 0;
                        byte_cnt     <= 0;
                        ifm_wr_addr  <= 0;
                        wgt_wr_addr  <= 0;
                        bias_wr_addr <= 0;
                        bias_pack_idx <= 0;
                        // Kick IFM DMA
                        axi_rd_addr  <= dma_ifm_src;
                        axi_rd_len   <= dma_ifm_len[23:0];
                        axi_rd_start <= 1;
                        axi_rd_ready <= 1;
                        state        <= S_LOAD_IFM;
                    end
                end

                // ----------------------------------------------------------
                S_LOAD_IFM: begin
                    ifm_wr_en <= 1;
                    if (axi_rd_valid && axi_rd_ready) begin
                        ifm_din     <= axi_rd_data;
                        ifm_we      <= 1;
                        ifm_wr_addr <= ifm_wr_addr + 1;
                    end
                    if (axi_rd_done) begin
                        axi_rd_ready <= 0;
                        ifm_wr_en    <= 0;
                        // Start weight DMA
                        axi_rd_addr  <= dma_wgt_src;
                        axi_rd_len   <= dma_wgt_len[23:0];
                        axi_rd_start <= 1;
                        axi_rd_ready <= 1;
                        state        <= S_LOAD_WGT;
                    end
                end

                // ----------------------------------------------------------
                S_LOAD_WGT: begin
                    wgt_wr_en <= 1;
                    if (axi_rd_valid && axi_rd_ready) begin
                        wgt_din     <= axi_rd_data;
                        wgt_we      <= 1;
                        wgt_wr_addr <= wgt_wr_addr + 1;
                    end
                    if (axi_rd_done) begin
                        axi_rd_ready <= 0;
                        wgt_wr_en    <= 0;
                        // Start bias DMA
                        axi_rd_addr  <= dma_bias_src;
                        axi_rd_len   <= dma_bias_len[23:0];
                        axi_rd_start <= 1;
                        axi_rd_ready <= 1;
                        bias_pack_idx <= 0;
                        state        <= S_LOAD_BIAS;
                    end
                end

                // ----------------------------------------------------------
                // Bias is INT32: pack 4 bytes before writing to 32-bit BRAM
                S_LOAD_BIAS: begin
                    if (axi_rd_valid && axi_rd_ready) begin
                        bias_word_buf[8*bias_pack_idx +: 8] <= axi_rd_data;
                        if (bias_pack_idx == 3) begin
                            bias_wr_en   <= 1;
                            bias_we      <= 1;
                            bias_din     <= bias_word_buf;
                            bias_wr_addr <= bias_wr_addr + 1;
                            bias_pack_idx <= 0;
                        end else
                            bias_pack_idx <= bias_pack_idx + 1;
                    end
                    if (axi_rd_done) begin
                        axi_rd_ready <= 0;
                        bias_wr_en   <= 0;
                        state        <= S_COMPUTE;
                    end
                end

                // ----------------------------------------------------------
                S_COMPUTE: begin
                    conv_start <= 1;
                    if (conv_done)
                        state <= S_SAVE_OFM;
                end

                // ----------------------------------------------------------
                // Read OFM from BRAM and stream to DDR via AXI4 write
                S_SAVE_OFM: begin
                    ofm_rd_addr  <= 0;
                    ofm_rd_en    <= 1;
                    axi_wr_addr  <= dma_ofm_dst;
                    axi_wr_len   <= dma_ofm_len[23:0];
                    axi_wr_start <= 1;
                    byte_cnt     <= 0;
                    state        <= S_OFM_READ;
                end

                // ----------------------------------------------------------
                S_OFM_READ: begin
                    ofm_rd_en    <= 1;
                    axi_wr_valid <= 0;

                    if (axi_wr_ready) begin
                        axi_wr_data  <= ofm_dout;
                        axi_wr_valid <= 1;
                        ofm_rd_addr  <= ofm_rd_addr + 1;
                        byte_cnt     <= byte_cnt + 1;
                    end

                    if (axi_wr_done) begin
                        axi_wr_valid <= 0;
                        ofm_rd_en    <= 0;
                        state        <= S_DONE;
                    end
                end

                // ----------------------------------------------------------
                S_DONE: begin
                    status_busy <= 0;
                    status_done <= 1;
                    state       <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end

endmodule
