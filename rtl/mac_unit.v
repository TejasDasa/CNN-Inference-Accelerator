// =============================================================================
// mac_unit.v — Signed 8x8 Multiply-Accumulate Unit
// =============================================================================
// Computes: acc <= acc + (a * b)
// a, b : signed INT8 operands
// acc  : signed 32-bit accumulator (wide enough to prevent overflow for
//        worst-case sum of 9 * 256 * 127^2 < 2^31)
// clear: synchronously resets accumulator to 0
// en   : accumulate enable
// =============================================================================
module mac_unit (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        en,
    input  wire        clear,
    input  wire signed [7:0]  a,       // activation (INT8)
    input  wire signed [7:0]  b,       // weight     (INT8)
    output reg  signed [31:0] acc      // accumulator
);

    wire signed [15:0] product;
    assign product = a * b;            // 8x8 signed multiply -> 16-bit

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            acc <= 32'sd0;
        else if (clear)
            acc <= 32'sd0;
        else if (en)
            acc <= acc + {{16{product[15]}}, product}; // sign-extend to 32-bit
    end

endmodule
