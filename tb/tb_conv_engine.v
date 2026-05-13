// =============================================================================
// tb_conv_engine.v — Testbench for conv_engine (1x1 kernel smoke test)
// =============================================================================
// Tests a simple 1x1 convolution on a 4x4 IFM with 1 input channel,
// 2 output channels, no padding, stride 1.
// Expected OFM[oh][ow][oc] = requant(ReLU(IFM[oh][ow][0] * W[oc][0][0][0] + bias[oc]))
// =============================================================================
`timescale 1ns/1ps

module tb_conv_engine;

    // -----------------------------------------------------------------------
    // Parameters
    // -----------------------------------------------------------------------
    localparam IFM_ABITS = 14;
    localparam WGT_ABITS = 15;
    localparam OFM_ABITS = 14;

    // -----------------------------------------------------------------------
    // DUT signals
    // -----------------------------------------------------------------------
    reg  clk, rst_n;
    reg  start;
    wire done, busy;

    // Layer config
    reg [9:0] ifm_h, ifm_w, c_in;
    reg [9:0] ofm_h, ofm_w, c_out;
    reg [3:0] kern_h, kern_w;
    reg [3:0] stride, pad;
    reg [4:0] rshift;
    reg signed [7:0] out_zp;
    reg relu_en;

    // BRAM model ports
    reg  [IFM_ABITS-1:0] ifm_addr;
    reg                   ifm_en;
    reg  [WGT_ABITS-1:0] wgt_addr;
    reg                   wgt_en;
    reg  [OFM_ABITS-1:0] ofm_addr;
    reg                   ofm_we;
    reg  [7:0]            ofm_din;
    reg  [7:0]            bias_addr;
    reg                   bias_en;

    // BRAM outputs (driven by memory models below)
    wire [7:0]  ifm_dout;
    wire [7:0]  wgt_dout;
    wire [31:0] bias_dout;

    // -----------------------------------------------------------------------
    // Memory models
    // -----------------------------------------------------------------------
    reg [7:0]  ifm_mem  [0:16383];
    reg [7:0]  wgt_mem  [0:32767];
    reg [31:0] bias_mem [0:255];
    reg [7:0]  ofm_mem  [0:16383];

    // Registered BRAM reads (1 cycle latency)
    reg [7:0]  ifm_dout_r;
    reg [7:0]  wgt_dout_r;
    reg [31:0] bias_dout_r;
    always @(posedge clk) begin
        if (ifm_en)  ifm_dout_r  <= ifm_mem[ifm_addr];
        if (wgt_en)  wgt_dout_r  <= wgt_mem[wgt_addr];
        if (bias_en) bias_dout_r <= bias_mem[bias_addr[7:0]];
    end
    assign ifm_dout  = ifm_dout_r;
    assign wgt_dout  = wgt_dout_r;
    assign bias_dout = bias_dout_r;

    // Capture OFM writes
    always @(posedge clk) begin
        if (ofm_we) ofm_mem[ofm_addr] <= ofm_din;
    end

    // -----------------------------------------------------------------------
    // DUT instantiation
    // -----------------------------------------------------------------------
    conv_engine #(
        .N_PE      (1),
        .IFM_ABITS (IFM_ABITS),
        .WGT_ABITS (WGT_ABITS),
        .OFM_ABITS (OFM_ABITS)
    ) dut (
        .clk       (clk),
        .rst_n     (rst_n),
        .start     (start),
        .done      (done),
        .busy      (busy),
        .ifm_h     (ifm_h),    .ifm_w  (ifm_w),   .c_in   (c_in),
        .ofm_h     (ofm_h),    .ofm_w  (ofm_w),   .c_out  (c_out),
        .kern_h    (kern_h),   .kern_w (kern_w),
        .stride    (stride),   .pad    (pad),
        .rshift    (rshift),   .out_zp (out_zp),
        .relu_en   (relu_en),
        .ifm_addr  (ifm_addr), .ifm_en (ifm_en),   .ifm_dout(ifm_dout),
        .wgt_addr  (wgt_addr), .wgt_en (wgt_en),   .wgt_dout(wgt_dout),
        .ofm_addr  (ofm_addr), .ofm_we (ofm_we),   .ofm_din (ofm_din),
        .bias_addr (bias_addr),.bias_en(bias_en),  .bias_dout(bias_dout)
    );

    // Clock
    initial clk = 0;
    always #5 clk = ~clk;

    // -----------------------------------------------------------------------
    // Helper: fill a 4x4x1 IFM with values 1..16
    // -----------------------------------------------------------------------
    integer i, j;
    task init_memories;
        integer v;
        begin
            // IFM: 4x4x1, values 1..16 (channel-last layout)
            for (i = 0; i < 4; i = i + 1)
                for (j = 0; j < 4; j = j + 1)
                    ifm_mem[i*4 + j] = i*4 + j + 1; // 1..16

            // Weights: C_OUT=2, C_IN=1, KH=1, KW=1
            //  W[0][0][0][0] = 2  -> scale by 2
            //  W[1][0][0][0] = -1 -> scale by -1
            wgt_mem[0] = 8'sd2;   // oc=0
            wgt_mem[1] = -8'sd1;  // oc=1 (stored as 2's complement)

            // Bias: both 0 for simplicity
            bias_mem[0] = 32'sd0;
            bias_mem[1] = 32'sd0;
        end
    endtask

    // -----------------------------------------------------------------------
    // Expected output computation
    // rshift=0, out_zp=0, relu_en=1
    // OFM[oh][ow][0] = clip(relu(IFM[oh][ow][0] * 2), 0, 255)
    // OFM[oh][ow][1] = clip(relu(IFM[oh][ow][0] * -1), 0, 255) = 0 (all negated)
    // -----------------------------------------------------------------------
    integer errors;

    initial begin
        errors = 0;
        rst_n = 0; start = 0;
        ifm_h = 4; ifm_w = 4; c_in = 1;
        ofm_h = 4; ofm_w = 4; c_out = 2;
        kern_h = 1; kern_w = 1;
        stride = 1; pad = 0;
        rshift = 0; out_zp = 0; relu_en = 1;

        // Initialise memories BEFORE reset de-asserts
        init_memories;

        repeat(4) @(posedge clk);
        rst_n = 1;
        repeat(2) @(posedge clk);

        // Pulse start
        @(negedge clk); start = 1;
        @(posedge clk); #1; start = 0;

        // Wait for done
        @(posedge done);
        @(posedge clk); #1;

        $display("Convolution complete. Checking OFM...");

        // Check OFM: layout [oh][ow][oc]
        for (i = 0; i < 4; i = i + 1) begin
            for (j = 0; j < 4; j = j + 1) begin : chk
                integer addr_oc0, addr_oc1;
                integer ifm_val, exp_oc0, exp_oc1;
                addr_oc0 = i*4*2 + j*2 + 0;
                addr_oc1 = i*4*2 + j*2 + 1;
                ifm_val  = i*4 + j + 1;
                exp_oc0  = ifm_val * 2;
                exp_oc1  = 0; // relu clips negative

                if (ofm_mem[addr_oc0] !== exp_oc0[7:0]) begin
                    $display("FAIL OFM[%0d][%0d][0]: expected %0d, got %0d",
                             i, j, exp_oc0, ofm_mem[addr_oc0]);
                    errors = errors + 1;
                end
                if (ofm_mem[addr_oc1] !== exp_oc1) begin
                    $display("FAIL OFM[%0d][%0d][1]: expected %0d, got %0d",
                             i, j, exp_oc1, ofm_mem[addr_oc1]);
                    errors = errors + 1;
                end
            end
        end

        if (errors == 0) $display("ALL CONV ENGINE TESTS PASSED");
        else             $display("%0d TEST(S) FAILED", errors);
        $finish;
    end

    // Timeout: 10 ms
    initial begin
        #10_000_000;
        $display("TIMEOUT - convolution took too long");
        $finish;
    end

endmodule
