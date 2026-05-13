// =============================================================================
// relu_requant.v — ReLU + Requantization (INT32 -> INT8)
// =============================================================================
// After accumulation the partial sum is INT32.  This module:
//   1. Adds the INT32 bias
//   2. Applies arithmetic right-shift (multiply by M = 1/2^rshift) to scale
//      back to INT8 range.  The shift value encodes the combined scale factor
//      scale_w * scale_x / scale_y that was pre-computed offline.
//   3. Adds the output zero-point (for asymmetric quantization)
//   4. ReLU: clips negative values to out_zero_point
//   5. Saturates/clips to [0, 255] for UINT8 output
//
// Formula:
//   q_out = clip( round( (acc + bias) >> rshift ) + out_zp, 0, 255 )
//   then ReLU: if q_out < out_zp => q_out = out_zp
// =============================================================================
module relu_requant (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        valid_in,
    input  wire signed [31:0] acc,         // raw accumulator from PE array
    input  wire signed [31:0] bias,        // INT32 pre-scaled bias
    input  wire        [4:0]  rshift,      // right-shift amount [0..31]
    input  wire signed [7:0]  out_zp,      // output zero-point (INT8)
    input  wire               relu_en,     // 1 = apply ReLU
    output reg         [7:0]  q_out,       // quantized UINT8 output
    output reg                valid_out
);

    // Pipeline stage 1: bias add + round
    reg signed [31:0] biased;
    reg [4:0]  rshift_r;
    reg signed [7:0] out_zp_r;
    reg valid_s1, relu_en_r;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            biased     <= 0;
            rshift_r   <= 0;
            out_zp_r   <= 0;
            valid_s1   <= 0;
            relu_en_r  <= 0;
        end else begin
            // Add rounding term (0.5 before shift = 1 << (rshift-1))
            biased    <= acc + bias + (rshift > 0 ? (32'sd1 << (rshift - 1)) : 0);
            rshift_r  <= rshift;
            out_zp_r  <= out_zp;
            valid_s1  <= valid_in;
            relu_en_r <= relu_en;
        end
    end

    // Pipeline stage 2: arithmetic right-shift, zero-point add, clip
    reg signed [31:0] shifted;
    reg signed [31:0] zp_added;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            q_out     <= 8'd0;
            valid_out <= 1'b0;
        end else begin
            shifted  = $signed(biased) >>> rshift_r;
            zp_added = shifted + {{24{out_zp_r[7]}}, out_zp_r};

            if (relu_en_r && (zp_added < {{24{out_zp_r[7]}}, out_zp_r}))
                zp_added = {{24{out_zp_r[7]}}, out_zp_r}; // ReLU floor = out_zp

            // Saturate to UINT8 [0, 255]
            if (zp_added < 0)
                q_out <= 8'd0;
            else if (zp_added > 255)
                q_out <= 8'd255;
            else
                q_out <= zp_added[7:0];

            valid_out <= valid_s1;
        end
    end

endmodule
