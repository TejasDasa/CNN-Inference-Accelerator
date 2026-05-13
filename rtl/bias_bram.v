// =============================================================================
// bias_bram.v — Single-Port BRAM for INT32 Bias Storage
// =============================================================================
// Stores up to 256 INT32 biases (one per output channel).
// Port A is used by both DMA (write) and conv engine (read) via mux.
// =============================================================================
module bias_bram #(
    parameter DEPTH      = 256,
    parameter ADDR_WIDTH = 8
)(
    input  wire                  clk,
    input  wire                  en,
    input  wire                  we,
    input  wire [ADDR_WIDTH-1:0] addr,
    input  wire [31:0]           din,
    output reg  [31:0]           dout
);

    (* ram_style = "block" *)
    reg [31:0] mem [0:DEPTH-1];

    always @(posedge clk) begin
        if (en) begin
            if (we)
                mem[addr] <= din;
            dout <= mem[addr];
        end
    end

    integer k;
    initial begin
        for (k = 0; k < DEPTH; k = k + 1)
            mem[k] = 32'h00000000;
    end

endmodule
