// =============================================================================
// pe_array.v — Array of N_PE Parallel MAC Units
// =============================================================================
// Instantiates N_PE mac_unit cores.  All share the same clear/en control but
// receive independent (activation, weight) pairs.  The outputs are summed into
// a single 32-bit partial-sum register every cycle, enabling N_PE MACs worth
// of throughput per clock.
//
// Typical use: set N_PE = 8 so that 8 kernel elements are processed in one
// clock cycle, reducing inner-loop latency by 8x.
// =============================================================================
module pe_array #(
    parameter N_PE = 8          // number of parallel MAC units
)(
    input  wire                     clk,
    input  wire                     rst_n,
    input  wire                     en,         // accumulate enable
    input  wire                     clear,      // reset all accumulators
    input  wire signed [8*N_PE-1:0] act_flat,  // packed INT8 activations
    input  wire signed [8*N_PE-1:0] wgt_flat,  // packed INT8 weights
    output wire signed [31:0]        acc_sum    // sum across all PE accumulators
);

    wire signed [31:0] pe_acc [0:N_PE-1];

    genvar i;
    generate
        for (i = 0; i < N_PE; i = i + 1) begin : gen_pe
            mac_unit u_mac (
                .clk   (clk),
                .rst_n (rst_n),
                .en    (en),
                .clear (clear),
                .a     (act_flat[8*i +: 8]),
                .b     (wgt_flat[8*i +: 8]),
                .acc   (pe_acc[i])
            );
        end
    endgenerate

    // Combinational reduction tree (synthesiser will pipeline if needed)
    reg signed [31:0] sum;
    integer j;
    always @(*) begin
        sum = 32'sd0;
        for (j = 0; j < N_PE; j = j + 1)
            sum = sum + pe_acc[j];
    end
    assign acc_sum = sum;

endmodule
