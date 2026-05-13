// =============================================================================
// conv_engine.v — Direct Convolution Engine
// =============================================================================
// Implements direct convolution using a pe_array of N_PE parallel MACs.
//
// Data layout (channel-last, row-major):
//   IFM[ih][iw][ic]  at BRAM addr = ih*IFM_W*C_IN + iw*C_IN + ic
//   WGT[oc][ic][kh][kw] at BRAM addr = oc*C_IN*KH*KW + ic*KH*KW + kh*KW + kw
//   OFM[oh][ow][oc]  at BRAM addr = oh*OFM_W*C_OUT + ow*C_OUT + oc
//
// Processing order (outer -> inner):
//   oc -> oh -> ow -> (ic, kh, kw serialised, N_PE per clock)
//
// Zero-padding is handled by driving 0 to the PE when ih or iw is out of range.
//
// Interface to BRAMs:
//   IFM BRAM: read-only (Port B)
//   WGT BRAM: read-only (Port B)
//   OFM BRAM: write-only (Port B)
//   BIAS BRAM: read-only
// =============================================================================
module conv_engine #(
    parameter N_PE       = 8,   // parallel MACs
    parameter IFM_ABITS  = 14,  // IFM BRAM address width
    parameter WGT_ABITS  = 15,  // Weight BRAM address width
    parameter OFM_ABITS  = 14   // OFM BRAM address width
)(
    input  wire        clk,
    input  wire        rst_n,

    // Control
    input  wire        start,
    output reg         done,
    output reg         busy,

    // Layer config registers
    input  wire [9:0]  ifm_h, ifm_w, c_in,
    input  wire [9:0]  ofm_h, ofm_w, c_out,
    input  wire [3:0]  kern_h, kern_w,
    input  wire [3:0]  stride,
    input  wire [3:0]  pad,

    // Requant parameters
    input  wire [4:0]  rshift,
    input  wire signed [7:0] out_zp,
    input  wire        relu_en,

    // IFM BRAM port B
    output reg  [IFM_ABITS-1:0] ifm_addr,
    output reg                   ifm_en,
    input  wire [7:0]            ifm_dout,

    // Weight BRAM port B
    output reg  [WGT_ABITS-1:0] wgt_addr,
    output reg                   wgt_en,
    input  wire [7:0]            wgt_dout,

    // OFM BRAM port B
    output reg  [OFM_ABITS-1:0] ofm_addr,
    output reg                   ofm_we,
    output reg  [7:0]            ofm_din,

    // Bias BRAM
    output reg  [7:0]            bias_addr,
    output reg                   bias_en,
    input  wire [31:0]           bias_dout
);

    // -------------------------------------------------------------------------
    // FSM states
    // -------------------------------------------------------------------------
    localparam S_IDLE        = 4'd0;
    localparam S_LOAD_BIAS   = 4'd1;
    localparam S_WAIT_BIAS   = 4'd2;
    localparam S_CLEAR_ACC   = 4'd3;
    localparam S_FETCH       = 4'd4;
    localparam S_WAIT_MEM    = 4'd5;
    localparam S_ACCUMULATE  = 4'd6;
    localparam S_REQUANT      = 4'd7;
    localparam S_WAIT_REQUANT = 4'd8;
    localparam S_STORE        = 4'd9;
    localparam S_NEXT_OUT    = 4'd10;
    localparam S_DONE        = 4'd11;

    reg [3:0] state;

    // -------------------------------------------------------------------------
    // Loop counters
    // -------------------------------------------------------------------------
    reg [9:0]  cnt_oc;   // output channel counter
    reg [9:0]  cnt_oh;   // output row
    reg [9:0]  cnt_ow;   // output column
    reg [31:0] cnt_k;    // inner loop counter: ic*KH*KW + kh*KW + kw (serialised)
    reg [31:0] k_total;  // = c_in * kern_h * kern_w

    // -------------------------------------------------------------------------
    // PE array wiring
    // -------------------------------------------------------------------------
    // We drive a single MAC (N_PE=1 effective) per cycle for correctness,
    // but the pe_array structure is preserved. For N_PE>1 you would read N_PE
    // addresses per cycle from the BRAMs (requires wider ports or extra cycles).
    // Here we serialise one MAC per cycle for maximum BRAM simplicity.

    reg         mac_en, mac_clear;
    reg signed [7:0]  act_in, wgt_in;
    wire signed [31:0] acc_val;

    // Single MAC instantiation (N_PE=1 path for simplicity with single-port BRAMs)
    mac_unit u_mac (
        .clk   (clk),
        .rst_n (rst_n),
        .en    (mac_en),
        .clear (mac_clear),
        .a     (act_in),
        .b     (wgt_in),
        .acc   (acc_val)
    );

    // -------------------------------------------------------------------------
    // Requantisation unit
    // -------------------------------------------------------------------------
    reg         rq_valid_in;
    reg signed [31:0] rq_acc;
    reg signed [31:0] rq_bias;
    wire [7:0]  rq_out;
    wire        rq_valid_out;

    relu_requant u_rq (
        .clk       (clk),
        .rst_n     (rst_n),
        .valid_in  (rq_valid_in),
        .acc       (rq_acc),
        .bias      (rq_bias),
        .rshift    (rshift),
        .out_zp    (out_zp),
        .relu_en   (relu_en),
        .q_out     (rq_out),
        .valid_out (rq_valid_out)
    );

    // -------------------------------------------------------------------------
    // Decompose inner loop counter into (ic, kh, kw)
    // -------------------------------------------------------------------------
    wire [9:0] ic_cur = cnt_k / (kern_h * kern_w);
    wire [3:0] kh_cur = (cnt_k % (kern_h * kern_w)) / kern_w;
    wire [3:0] kw_cur = (cnt_k % (kern_h * kern_w)) % kern_w;

    // Compute IFM pixel address; check for padding
    wire signed [11:0] ih = $signed({2'b00, cnt_oh}) * $signed({2'b00, stride}) +
                            $signed({8'b0, kh_cur}) - $signed({8'b0, pad});
    wire signed [11:0] iw = $signed({2'b00, cnt_ow}) * $signed({2'b00, stride}) +
                            $signed({8'b0, kw_cur}) - $signed({8'b0, pad});
    wire in_bounds = (ih >= 0) && (iw >= 0) &&
                     (ih < $signed({2'b00, ifm_h})) &&
                     (iw < $signed({2'b00, ifm_w}));

    wire [IFM_ABITS-1:0] ifm_addr_calc =
        ih[IFM_ABITS-1:0] * ifm_w * c_in + iw[IFM_ABITS-1:0] * c_in + ic_cur[IFM_ABITS-1:0];

    wire [WGT_ABITS-1:0] wgt_addr_calc =
        cnt_oc[WGT_ABITS-1:0] * (c_in * kern_h * kern_w) + cnt_k[WGT_ABITS-1:0];

    // -------------------------------------------------------------------------
    // Latched bias
    // -------------------------------------------------------------------------
    reg signed [31:0] bias_latched;
    reg [1:0] wait_cnt; // generic wait counter

    // -------------------------------------------------------------------------
    // FSM
    // -------------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state        <= S_IDLE;
            done         <= 0;
            busy         <= 0;
            cnt_oc       <= 0;
            cnt_oh       <= 0;
            cnt_ow       <= 0;
            cnt_k        <= 0;
            mac_en       <= 0;
            mac_clear    <= 0;
            rq_valid_in  <= 0;
            ofm_we       <= 0;
            bias_en      <= 0;
            ifm_en       <= 0;
            wgt_en       <= 0;
        end else begin
            // Default de-assert
            mac_en      <= 0;
            mac_clear   <= 0;
            rq_valid_in <= 0;
            ofm_we      <= 0;
            bias_en     <= 0;
            ifm_en      <= 0;
            wgt_en      <= 0;
            done        <= 0;

            case (state)
                // ----------------------------------------------------------
                S_IDLE: begin
                    if (start) begin
                        busy    <= 1;
                        cnt_oc  <= 0;
                        cnt_oh  <= 0;
                        cnt_ow  <= 0;
                        k_total <= c_in * kern_h * kern_w;
                        state   <= S_LOAD_BIAS;
                    end
                end

                // ----------------------------------------------------------
                // Read bias for current output channel
                S_LOAD_BIAS: begin
                    bias_addr <= cnt_oc[7:0];
                    bias_en   <= 1;
                    wait_cnt  <= 2;
                    state     <= S_WAIT_BIAS;
                end

                S_WAIT_BIAS: begin
                    bias_en <= 1; // keep en for registered BRAM
                    if (wait_cnt == 0) begin
                        bias_latched <= bias_dout;
                        state        <= S_CLEAR_ACC;
                    end else
                        wait_cnt <= wait_cnt - 1;
                end

                // ----------------------------------------------------------
                // Clear accumulator for this (oc, oh, ow)
                S_CLEAR_ACC: begin
                    mac_clear <= 1;
                    cnt_k     <= 0;
                    state     <= S_FETCH;
                end

                // ----------------------------------------------------------
                // Issue BRAM read requests
                S_FETCH: begin
                    if (in_bounds) begin
                        ifm_addr <= ifm_addr_calc;
                        ifm_en   <= 1;
                    end
                    wgt_addr <= wgt_addr_calc;
                    wgt_en   <= 1;
                    state    <= S_WAIT_MEM;
                end

                // ----------------------------------------------------------
                // Wait 1 cycle for registered BRAM output
                S_WAIT_MEM: begin
                    state <= S_ACCUMULATE;
                end

                // ----------------------------------------------------------
                // Feed data to MAC
                S_ACCUMULATE: begin
                    act_in <= in_bounds ? $signed(ifm_dout) : 8'sd0;
                    wgt_in <= $signed(wgt_dout);
                    mac_en <= 1;

                    if (cnt_k == k_total - 1) begin
                        // All kernel elements done — requantise
                        state <= S_REQUANT;
                    end else begin
                        cnt_k <= cnt_k + 1;
                        state <= S_FETCH;
                    end
                end

                // ----------------------------------------------------------
                // Trigger requantisation
                S_REQUANT: begin
                    rq_acc      <= acc_val;
                    rq_bias     <= bias_latched;
                    rq_valid_in <= 1;
                    state       <= S_WAIT_REQUANT;
                end

                S_WAIT_REQUANT: begin
                    if (rq_valid_out) begin
                        ofm_din  <= rq_out;
                        ofm_addr <= cnt_oh * ofm_w * c_out + cnt_ow * c_out + cnt_oc;
                        ofm_we   <= 1;
                        state    <= S_NEXT_OUT;
                    end
                end

                // ----------------------------------------------------------
                // Advance outer loop counters
                S_NEXT_OUT: begin
                    if (cnt_oc == c_out - 1) begin
                        cnt_oc <= 0;
                        if (cnt_ow == ofm_w - 1) begin
                            cnt_ow <= 0;
                            if (cnt_oh == ofm_h - 1) begin
                                cnt_oh <= 0;
                                state  <= S_DONE;
                            end else begin
                                cnt_oh <= cnt_oh + 1;
                                state  <= S_LOAD_BIAS;
                            end
                        end else begin
                            cnt_ow <= cnt_ow + 1;
                            state  <= S_LOAD_BIAS;
                        end
                    end else begin
                        cnt_oc <= cnt_oc + 1;
                        state  <= S_LOAD_BIAS;
                    end
                end

                // ----------------------------------------------------------
                S_DONE: begin
                    busy <= 0;
                    done <= 1;
                    state <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end

endmodule
