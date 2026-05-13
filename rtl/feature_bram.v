// =============================================================================
// feature_bram.v — True Dual-Port BRAM for Feature Map Storage
// =============================================================================
// Used for both input feature map (IFM) and output feature map (OFM).
// Port A: DMA read/write (fill IFM from DDR, drain OFM to DDR)
// Port B: Conv engine read/write
//
// Width  = 8 bits (UINT8 per address)
// Depth  = DEPTH (default 16384 = 16 KB, e.g. 32x32x16 IFM tile)
// =============================================================================
module feature_bram #(
    parameter DEPTH      = 16384,
    parameter ADDR_WIDTH = 14
)(
    // Port A — DMA / PS side
    input  wire                  clk_a,
    input  wire                  en_a,
    input  wire                  we_a,
    input  wire [ADDR_WIDTH-1:0] addr_a,
    input  wire [7:0]            din_a,
    output reg  [7:0]            dout_a,

    // Port B — Conv engine side
    input  wire                  clk_b,
    input  wire                  en_b,
    input  wire                  we_b,
    input  wire [ADDR_WIDTH-1:0] addr_b,
    input  wire [7:0]            din_b,
    output reg  [7:0]            dout_b
);

    (* ram_style = "block" *)
    reg [7:0] mem [0:DEPTH-1];

    // Port A
    always @(posedge clk_a) begin
        if (en_a) begin
            if (we_a)
                mem[addr_a] <= din_a;
            dout_a <= mem[addr_a];
        end
    end

    // Port B
    always @(posedge clk_b) begin
        if (en_b) begin
            if (we_b)
                mem[addr_b] <= din_b;
            dout_b <= mem[addr_b];
        end
    end

    integer k;
    initial begin
        for (k = 0; k < DEPTH; k = k + 1)
            mem[k] = 8'h00;
    end

endmodule
