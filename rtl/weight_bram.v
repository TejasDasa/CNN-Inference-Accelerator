// =============================================================================
// weight_bram.v — True Dual-Port BRAM for Weight Storage
// =============================================================================
// Port A: write-only  (DMA fills weights from DDR)
// Port B: read-only   (convolution engine reads weights)
//
// Width  = 8 bits (one INT8 weight per address)
// Depth  = DEPTH (default 32768 = 32 KB, enough for 64x32x3x3 filter bank)
//
// Synthesises to Xilinx Block RAM using XPM or inferred BRAM.
// =============================================================================
module weight_bram #(
    parameter DEPTH      = 32768,       // number of INT8 entries
    parameter ADDR_WIDTH = 15           // log2(DEPTH)
)(
    // Port A — write (DMA side)
    input  wire                  clk_a,
    input  wire                  en_a,
    input  wire                  we_a,
    input  wire [ADDR_WIDTH-1:0] addr_a,
    input  wire [7:0]            din_a,

    // Port B — read (conv engine side)
    input  wire                  clk_b,
    input  wire                  en_b,
    input  wire [ADDR_WIDTH-1:0] addr_b,
    output reg  [7:0]            dout_b
);

    (* ram_style = "block" *)
    reg [7:0] mem [0:DEPTH-1];

    // Port A — synchronous write
    always @(posedge clk_a) begin
        if (en_a && we_a)
            mem[addr_a] <= din_a;
    end

    // Port B — synchronous read
    always @(posedge clk_b) begin
        if (en_b)
            dout_b <= mem[addr_b];
    end

    // Initialise to zero (simulation aid; synthesis ignores)
    integer k;
    initial begin
        for (k = 0; k < DEPTH; k = k + 1)
            mem[k] = 8'h00;
    end

endmodule
