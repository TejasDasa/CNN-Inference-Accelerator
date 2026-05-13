// =============================================================================
// pool_unit.v — 2x2 Max Pooling Unit
// =============================================================================
// Accepts UINT8 pixels streamed row by row (C channels interleaved, channel-
// last layout: pixel[0..C-1] then next pixel).  Outputs one pixel per 4 input
// pixels after a 2x2 max-reduce window.
//
// Requires a line buffer (single line of width W_IN pixels x C channels).
// Simple FSM: collect 2 rows of 2 pixels each, output max.
//
// Parameterised for pool size = 2, stride = 2 (most common).
// =============================================================================
module pool_unit #(
    parameter MAX_W = 32,   // maximum input feature map width
    parameter C     = 1     // number of channels (channels processed serially)
)(
    input  wire       clk,
    input  wire       rst_n,
    // Input stream: pixel (UINT8), 1 channel per clock
    input  wire [7:0] pix_in,
    input  wire       pix_valid,
    // Control
    input  wire [9:0] width_in,    // actual input width (pixels)
    input  wire [9:0] channels,    // number of channels
    // Output stream
    output reg  [7:0] pix_out,
    output reg        pix_out_valid
);

    // Line buffer: stores one full row worth of pixels (channels interleaved)
    reg [7:0] line_buf [0 : MAX_W*C - 1];

    // State counters
    reg [9:0] col;          // current column in input row
    reg [9:0] row_in_win;   // 0 or 1 (which row of the 2x2 window we are on)
    reg [9:0] ch_cnt;       // channel counter within a pixel position
    reg [9:0] wid;          // latched width

    // Temporaries for max computation
    reg [7:0] top_val, bot_val, left_top, left_bot;

    // Write pointer into line buffer
    wire [9:0] buf_waddr = col * channels + ch_cnt;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            col           <= 0;
            row_in_win    <= 0;
            ch_cnt        <= 0;
            pix_out       <= 0;
            pix_out_valid <= 0;
        end else begin
            pix_out_valid <= 0;

            if (pix_valid) begin
                if (row_in_win == 0) begin
                    // First row of window: buffer the pixel
                    line_buf[buf_waddr] <= pix_in;
                end else begin
                    // Second row: compute max with buffered top row pixel
                    bot_val = pix_in;
                    top_val = line_buf[buf_waddr];

                    // Column 0 or 1 of the 2-wide window
                    if (col[0] == 0) begin
                        // Left pixel: just store temporaries
                        left_top <= top_val;
                        left_bot <= bot_val;
                    end else begin
                        // Right pixel: compute 2x2 max, emit result
                        begin : max_blk
                            reg [7:0] m0, m1, m;
                            m0 = (left_top > top_val) ? left_top : top_val;
                            m1 = (left_bot > bot_val) ? left_bot : bot_val;
                            m  = (m0 > m1) ? m0 : m1;
                            pix_out       <= m;
                            pix_out_valid <= 1;
                        end
                    end
                end

                // Advance counters
                if (ch_cnt == channels - 1) begin
                    ch_cnt <= 0;
                    if (col == width_in - 1) begin
                        col        <= 0;
                        row_in_win <= ~row_in_win;
                    end else
                        col <= col + 1;
                end else
                    ch_cnt <= ch_cnt + 1;
            end
        end
    end

endmodule
