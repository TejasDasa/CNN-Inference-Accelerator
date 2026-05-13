// =============================================================================
// tb_mac_unit.v — Testbench for mac_unit
// =============================================================================
`timescale 1ns/1ps

module tb_mac_unit;

    reg        clk, rst_n, en, clear;
    reg  signed [7:0]  a, b;
    wire signed [31:0] acc;

    mac_unit dut (
        .clk   (clk),
        .rst_n (rst_n),
        .en    (en),
        .clear (clear),
        .a     (a),
        .b     (b),
        .acc   (acc)
    );

    // 10 ns clock
    initial clk = 0;
    always #5 clk = ~clk;

    task mac_op;
        input signed [7:0] in_a, in_b;
        begin
            @(negedge clk);
            a = in_a; b = in_b; en = 1; clear = 0;
            @(posedge clk); #1;
            en = 0;
        end
    endtask

    integer errors;
    reg signed [31:0] expected;

    initial begin
        errors = 0;
        rst_n  = 0; en = 0; clear = 0; a = 0; b = 0;
        repeat(3) @(posedge clk);
        rst_n = 1;

        // Test 1: simple accumulation 3*4 + 5*6 = 12 + 30 = 42
        clear = 1; @(posedge clk); #1; clear = 0;
        mac_op(8'sd3, 8'sd4);
        mac_op(8'sd5, 8'sd6);
        @(posedge clk); #1;
        expected = 32'sd42;
        if (acc !== expected) begin
            $display("FAIL Test1: expected %0d, got %0d", expected, acc);
            errors = errors + 1;
        end else $display("PASS Test1: acc = %0d", acc);

        // Test 2: signed multiply — negative weight
        clear = 1; @(posedge clk); #1; clear = 0;
        mac_op(8'sd10, -8'sd3);   // -30
        mac_op(8'sd2,   8'sd5);   // +10  => total = -20
        @(posedge clk); #1;
        expected = -32'sd20;
        if (acc !== expected) begin
            $display("FAIL Test2: expected %0d, got %0d", expected, acc);
            errors = errors + 1;
        end else $display("PASS Test2: acc = %0d", acc);

        // Test 3: overflow boundary — 127*127 repeated 256 times = 4,128,768 < 2^31 OK
        clear = 1; @(posedge clk); #1; clear = 0;
        begin : t3
            integer i;
            for (i = 0; i < 256; i = i + 1)
                mac_op(8'sd127, 8'sd127);
        end
        @(posedge clk); #1;
        expected = 32'sd4128768; // 256 * 127 * 127
        if (acc !== expected) begin
            $display("FAIL Test3: expected %0d, got %0d", expected, acc);
            errors = errors + 1;
        end else $display("PASS Test3: acc = %0d", acc);

        // Test 4: clear
        clear = 1; @(posedge clk); #1; clear = 0;
        @(posedge clk); #1;
        if (acc !== 0) begin
            $display("FAIL Test4: clear did not zero acc, got %0d", acc);
            errors = errors + 1;
        end else $display("PASS Test4: clear works");

        if (errors == 0) $display("ALL TESTS PASSED");
        else             $display("%0d TEST(S) FAILED", errors);
        $finish;
    end

    // Timeout
    initial begin
        #100000;
        $display("TIMEOUT");
        $finish;
    end

endmodule
