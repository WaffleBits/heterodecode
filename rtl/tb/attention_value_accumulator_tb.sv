`timescale 1ns/1ps

module attention_value_accumulator_tb;
    localparam integer TOKENS = 3;
    localparam integer DIM = 4;

    logic clk = 1'b0;
    logic rst_n = 1'b0;
    logic start = 1'b0;
    logic [TOKENS*8-1:0] weights_flat;
    logic [TOKENS*DIM*8-1:0] values_flat;
    logic busy;
    logic done;
    logic [DIM*32-1:0] output_flat;
    logic [31:0] cycle_count;
    logic [31:0] bytes_read;

    always #5 clk = ~clk;

    attention_value_accumulator #(
        .TOKENS(TOKENS),
        .DIM(DIM)
    ) dut (.*);

    initial begin
        weights_flat[0 +: 8] = 8'sd1;
        weights_flat[8 +: 8] = 8'sd2;
        weights_flat[16 +: 8] = -8'sd1;

        values_flat[0 +: 8] = 8'sd1;
        values_flat[8 +: 8] = 8'sd2;
        values_flat[16 +: 8] = 8'sd3;
        values_flat[24 +: 8] = 8'sd4;
        values_flat[32 +: 8] = 8'sd2;
        values_flat[40 +: 8] = 8'sd0;
        values_flat[48 +: 8] = -8'sd2;
        values_flat[56 +: 8] = 8'sd1;
        values_flat[64 +: 8] = 8'sd3;
        values_flat[72 +: 8] = 8'sd1;
        values_flat[80 +: 8] = 8'sd1;
        values_flat[88 +: 8] = -8'sd1;

        repeat (3) @(negedge clk);
        rst_n = 1'b1;
        @(negedge clk);
        start = 1'b1;
        @(negedge clk);
        start = 1'b0;

        wait (done);
        #1;
        if ($signed(output_flat[0 +: 32]) !== 2)
            $fatal(1, "output0=%0d", $signed(output_flat[0 +: 32]));
        if ($signed(output_flat[32 +: 32]) !== 1)
            $fatal(1, "output1=%0d", $signed(output_flat[32 +: 32]));
        if ($signed(output_flat[64 +: 32]) !== -2)
            $fatal(1, "output2=%0d", $signed(output_flat[64 +: 32]));
        if ($signed(output_flat[96 +: 32]) !== 7)
            $fatal(1, "output3=%0d", $signed(output_flat[96 +: 32]));
        if (cycle_count !== 12 || bytes_read !== 15)
            $fatal(1, "accounting cycles=%0d bytes=%0d", cycle_count, bytes_read);
        $display(
            "PASS value_accumulator outputs=2,1,-2,7 cycles=%0d bytes=%0d",
            cycle_count,
            bytes_read
        );
        $finish;
    end
endmodule
