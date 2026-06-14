`timescale 1ns/1ps

module packed_int4_dot_product_tb;
    localparam integer DIM = 6;

    logic clk = 1'b0;
    logic rst_n = 1'b0;
    logic start = 1'b0;
    logic [DIM*8-1:0] activations_flat;
    logic [((DIM+1)/2)*8-1:0] packed_weights_flat;
    logic busy;
    logic done;
    logic signed [31:0] score;
    logic [31:0] cycle_count;
    logic [31:0] bytes_read;

    always #5 clk = ~clk;

    packed_int4_dot_product #(.DIM(DIM)) dut (.*);

    initial begin
        activations_flat[0 +: 8] = 8'sd1;
        activations_flat[8 +: 8] = -8'sd2;
        activations_flat[16 +: 8] = 8'sd3;
        activations_flat[24 +: 8] = 8'sd4;
        activations_flat[32 +: 8] = -8'sd1;
        activations_flat[40 +: 8] = 8'sd2;
        packed_weights_flat[0 +: 8] = 8'h2d;
        packed_weights_flat[8 +: 8] = 8'hf4;
        packed_weights_flat[16 +: 8] = 8'h37;

        repeat (3) @(negedge clk);
        rst_n = 1'b1;
        @(negedge clk);
        start = 1'b1;
        @(negedge clk);
        start = 1'b0;

        wait (done);
        #1;
        if (score !== 0)
            $fatal(1, "score=%0d", score);
        if (cycle_count !== DIM)
            $fatal(1, "cycle_count=%0d", cycle_count);
        if (bytes_read !== 9)
            $fatal(1, "bytes_read=%0d", bytes_read);
        $display(
            "PASS packed_int4 score=%0d cycles=%0d bytes=%0d",
            score,
            cycle_count,
            bytes_read
        );
        $finish;
    end
endmodule
