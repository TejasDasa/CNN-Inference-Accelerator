// =============================================================================
// axi4_master.v — AXI4 Master for Burst DDR Read/Write
// =============================================================================
// Connects to the Zynq PS S_AXI_HP0 port (64-bit, AXI4).
// Provides two simple interfaces:
//   READ  : give (src_addr, byte_len) → data streamed out byte by byte
//   WRITE : give (dst_addr, byte_len) + stream data in → burst write
//
// AXI4 data bus width = 64 bits (8 bytes per beat).
// Burst type  = INCR (burst length up to 256 beats = 2 KB per burst).
// Outstanding bursts = 1 (simple, no reordering needed).
//
// Limitations (intentional simplifications):
//   - Byte-aligned addresses only
//   - Transfer length must be a multiple of 8 bytes
//   - One outstanding transaction at a time
// =============================================================================
module axi4_master #(
    parameter AXI_ADDR_W = 32,
    parameter AXI_DATA_W = 64,          // Zynq HP port width
    parameter AXI_ID_W  = 6,
    parameter MAX_BURST  = 256          // max AXI4 beats per burst
)(
    input  wire                  clk,
    input  wire                  rst_n,

    // ----------------------------------------------------------------
    // Simple user read interface
    // ----------------------------------------------------------------
    input  wire                  rd_start,      // pulse to start read
    input  wire [AXI_ADDR_W-1:0] rd_addr,       // DDR byte address (8-byte aligned)
    input  wire [23:0]           rd_byte_len,   // total bytes to read (mult of 8)
    output reg                   rd_done,       // pulses when all bytes delivered
    // Output byte stream
    output reg  [7:0]            rd_data,
    output reg                   rd_valid,
    input  wire                  rd_ready,

    // ----------------------------------------------------------------
    // Simple user write interface
    // ----------------------------------------------------------------
    input  wire                  wr_start,      // pulse to start write
    input  wire [AXI_ADDR_W-1:0] wr_addr,
    input  wire [23:0]           wr_byte_len,
    output reg                   wr_done,
    // Input byte stream
    input  wire [7:0]            wr_data,
    input  wire                  wr_valid,
    output reg                   wr_ready,

    // ----------------------------------------------------------------
    // AXI4 master signals (connect to PS S_AXI_HP0)
    // ----------------------------------------------------------------
    // AR channel
    output reg  [AXI_ID_W-1:0]   M_AXI_ARID,
    output reg  [AXI_ADDR_W-1:0] M_AXI_ARADDR,
    output reg  [7:0]             M_AXI_ARLEN,   // burst length - 1
    output reg  [2:0]             M_AXI_ARSIZE,  // 3'b011 = 8 bytes
    output reg  [1:0]             M_AXI_ARBURST, // 2'b01 = INCR
    output reg                    M_AXI_ARVALID,
    input  wire                   M_AXI_ARREADY,
    // R channel
    input  wire [AXI_DATA_W-1:0]  M_AXI_RDATA,
    input  wire [1:0]             M_AXI_RRESP,
    input  wire                   M_AXI_RLAST,
    input  wire                   M_AXI_RVALID,
    output reg                    M_AXI_RREADY,

    // AW channel
    output reg  [AXI_ID_W-1:0]   M_AXI_AWID,
    output reg  [AXI_ADDR_W-1:0] M_AXI_AWADDR,
    output reg  [7:0]             M_AXI_AWLEN,
    output reg  [2:0]             M_AXI_AWSIZE,
    output reg  [1:0]             M_AXI_AWBURST,
    output reg                    M_AXI_AWVALID,
    input  wire                   M_AXI_AWREADY,
    // W channel
    output reg  [AXI_DATA_W-1:0]  M_AXI_WDATA,
    output reg  [AXI_DATA_W/8-1:0] M_AXI_WSTRB,
    output reg                    M_AXI_WLAST,
    output reg                    M_AXI_WVALID,
    input  wire                   M_AXI_WREADY,
    // B channel
    input  wire [1:0]             M_AXI_BRESP,
    input  wire                   M_AXI_BVALID,
    output reg                    M_AXI_BREADY
);

    // ----------------------------------------------------------------
    // READ FSM
    // ----------------------------------------------------------------
    localparam RD_IDLE     = 3'd0;
    localparam RD_ADDR     = 3'd1;
    localparam RD_DATA     = 3'd2;
    localparam RD_UNPACK   = 3'd3;
    localparam RD_DONE     = 3'd4;

    reg [2:0]            rd_state;
    reg [AXI_ADDR_W-1:0] rd_addr_r;
    reg [23:0]           rd_remain;       // bytes remaining
    reg [AXI_DATA_W-1:0] rd_beat_buf;     // current 64-bit beat
    reg [2:0]            rd_byte_idx;     // which byte within beat [0..7]
    reg [7:0]            rd_burst_beats;  // beats in current AXI burst

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rd_state      <= RD_IDLE;
            rd_done       <= 0;
            rd_valid      <= 0;
            M_AXI_ARVALID <= 0;
            M_AXI_RREADY  <= 0;
            M_AXI_ARSIZE  <= 3'b011;
            M_AXI_ARBURST <= 2'b01;
            M_AXI_ARID    <= 0;
        end else begin
            rd_done  <= 0;

            case (rd_state)
                // -------------------------------------------------------
                RD_IDLE: begin
                    rd_valid <= 0;
                    if (rd_start) begin
                        rd_addr_r  <= rd_addr;
                        rd_remain  <= rd_byte_len;
                        rd_state   <= RD_ADDR;
                    end
                end

                // -------------------------------------------------------
                RD_ADDR: begin
                    // Calculate burst length (max MAX_BURST beats, 8 bytes each)
                    begin : calc_burst
                        reg [23:0] beats_needed;
                        beats_needed = rd_remain >> 3; // divide by 8
                        if (beats_needed > MAX_BURST)
                            rd_burst_beats <= MAX_BURST - 1; // ARLEN = beats-1
                        else
                            rd_burst_beats <= beats_needed - 1;
                    end
                    M_AXI_ARADDR  <= rd_addr_r;
                    M_AXI_ARLEN   <= (rd_remain >> 3) > MAX_BURST ?
                                     MAX_BURST - 1 : (rd_remain >> 3) - 1;
                    M_AXI_ARVALID <= 1;
                    if (M_AXI_ARREADY) begin
                        M_AXI_ARVALID <= 0;
                        M_AXI_RREADY  <= 1;
                        rd_byte_idx   <= 0;
                        rd_state      <= RD_DATA;
                    end
                end

                // -------------------------------------------------------
                RD_DATA: begin
                    if (M_AXI_RVALID) begin
                        rd_beat_buf <= M_AXI_RDATA;
                        rd_byte_idx <= 0;
                        if (M_AXI_RLAST) begin
                            M_AXI_RREADY <= 0;
                            // Advance address for next burst
                            rd_addr_r <= rd_addr_r + ((rd_burst_beats + 1) << 3);
                        end
                        rd_state <= RD_UNPACK;
                    end
                end

                // -------------------------------------------------------
                // Stream bytes out of the 64-bit beat one at a time
                RD_UNPACK: begin
                    if (!rd_valid || rd_ready) begin
                        rd_data     <= rd_beat_buf[8*rd_byte_idx +: 8];
                        rd_valid    <= 1;
                        rd_remain   <= rd_remain - 1;
                        rd_byte_idx <= rd_byte_idx + 1;

                        if (rd_byte_idx == 7 || rd_remain == 1) begin
                            rd_valid <= 1; // last byte of this beat
                            if (rd_remain <= 1) begin
                                rd_state <= RD_DONE;
                            end else if (rd_byte_idx == 7) begin
                                // Fetch next beat (same burst or new burst)
                                if (!M_AXI_RREADY) begin
                                    // Need new burst
                                    rd_state <= RD_ADDR;
                                end else begin
                                    rd_state <= RD_DATA;
                                end
                            end
                        end
                    end
                end

                // -------------------------------------------------------
                RD_DONE: begin
                    rd_valid <= 0;
                    rd_done  <= 1;
                    rd_state <= RD_IDLE;
                end
            endcase
        end
    end

    // ----------------------------------------------------------------
    // WRITE FSM
    // ----------------------------------------------------------------
    localparam WR_IDLE      = 4'd0;
    localparam WR_ADDR      = 4'd1;
    localparam WR_COLLECT   = 4'd2;
    localparam WR_DATA      = 4'd3;
    localparam WR_RESP      = 4'd4;
    localparam WR_DONE      = 4'd5;

    reg [3:0]            wr_state;
    reg [AXI_ADDR_W-1:0] wr_addr_r;
    reg [23:0]           wr_remain;
    reg [AXI_DATA_W-1:0] wr_beat_buf;
    reg [2:0]            wr_byte_idx;
    reg [7:0]            wr_burst_beats;
    reg [7:0]            wr_beat_cnt;    // beats sent in current burst

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wr_state      <= WR_IDLE;
            wr_done       <= 0;
            wr_ready      <= 0;
            M_AXI_AWVALID <= 0;
            M_AXI_WVALID  <= 0;
            M_AXI_WLAST   <= 0;
            M_AXI_BREADY  <= 0;
            M_AXI_AWSIZE  <= 3'b011;
            M_AXI_AWBURST <= 2'b01;
            M_AXI_AWID    <= 0;
            M_AXI_WSTRB   <= {(AXI_DATA_W/8){1'b1}};
        end else begin
            wr_done <= 0;

            case (wr_state)
                // -------------------------------------------------------
                WR_IDLE: begin
                    wr_ready <= 0;
                    if (wr_start) begin
                        wr_addr_r  <= wr_addr;
                        wr_remain  <= wr_byte_len;
                        wr_state   <= WR_ADDR;
                    end
                end

                // -------------------------------------------------------
                WR_ADDR: begin
                    M_AXI_AWADDR  <= wr_addr_r;
                    M_AXI_AWLEN   <= (wr_remain >> 3) > MAX_BURST ?
                                     MAX_BURST - 1 : (wr_remain >> 3) - 1;
                    M_AXI_AWVALID <= 1;
                    wr_burst_beats <= (wr_remain >> 3) > MAX_BURST ?
                                      MAX_BURST - 1 : (wr_remain >> 3) - 1;
                    if (M_AXI_AWREADY) begin
                        M_AXI_AWVALID <= 0;
                        wr_byte_idx   <= 0;
                        wr_beat_cnt   <= 0;
                        wr_state      <= WR_COLLECT;
                        wr_ready      <= 1;
                    end
                end

                // -------------------------------------------------------
                // Pack bytes into 64-bit beat then send
                WR_COLLECT: begin
                    if (wr_valid && wr_ready) begin
                        wr_beat_buf[8*wr_byte_idx +: 8] <= wr_data;
                        wr_remain   <= wr_remain - 1;
                        wr_byte_idx <= wr_byte_idx + 1;

                        if (wr_byte_idx == 7 || wr_remain == 1) begin
                            wr_ready <= 0;
                            wr_state <= WR_DATA;
                        end
                    end
                end

                // -------------------------------------------------------
                WR_DATA: begin
                    if (!M_AXI_WVALID || M_AXI_WREADY) begin
                        M_AXI_WDATA  <= wr_beat_buf;
                        M_AXI_WVALID <= 1;
                        M_AXI_WLAST  <= (wr_beat_cnt == wr_burst_beats);
                        wr_beat_cnt  <= wr_beat_cnt + 1;

                        if (wr_beat_cnt == wr_burst_beats) begin
                            // Last beat of burst
                            wr_state <= WR_RESP;
                        end else begin
                            wr_byte_idx <= 0;
                            wr_state    <= WR_COLLECT;
                            wr_ready    <= 1;
                        end
                    end
                end

                // -------------------------------------------------------
                WR_RESP: begin
                    if (M_AXI_WREADY) M_AXI_WVALID <= 0;
                    M_AXI_BREADY <= 1;
                    M_AXI_WLAST  <= 0;
                    if (M_AXI_BVALID) begin
                        M_AXI_BREADY <= 0;
                        if (wr_remain == 0) begin
                            wr_state <= WR_DONE;
                        end else begin
                            // More data: issue next burst
                            wr_addr_r  <= wr_addr_r + ((wr_burst_beats + 1) << 3);
                            wr_beat_cnt <= 0;
                            wr_state   <= WR_ADDR;
                        end
                    end
                end

                // -------------------------------------------------------
                WR_DONE: begin
                    wr_done  <= 1;
                    wr_state <= WR_IDLE;
                end
            endcase
        end
    end

endmodule
