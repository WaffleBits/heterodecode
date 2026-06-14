`timescale 1ns/1ps

module kv_block_selector_tb;
    localparam integer DIM = 4;
    localparam integer NUM_BLOCKS = 4;
    localparam integer MAX_K = 2;
    localparam integer DATA_WIDTH = 8;
    localparam integer SCORE_WIDTH = 32;
    localparam integer ID_WIDTH = 2;

    logic clk = 1'b0;
    logic rst_n = 1'b0;
    logic load_valid = 1'b0;
    logic load_is_query = 1'b0;
    logic [ID_WIDTH-1:0] load_block_id = '0;
    logic [$clog2(DIM)-1:0] load_dimension = '0;
    logic signed [DATA_WIDTH-1:0] load_data = '0;
    logic start = 1'b0;
    logic [$clog2(MAX_K+1)-1:0] requested_k = 2;
    logic busy;
    logic done;
    logic [MAX_K*ID_WIDTH-1:0] selected_ids_flat;
    logic [MAX_K*SCORE_WIDTH-1:0] selected_scores_flat;
    logic [$clog2(MAX_K+1)-1:0] selected_count;
    logic [31:0] cycle_count;
    logic [31:0] bytes_read;

    integer query [0:DIM-1];
    integer summaries [0:NUM_BLOCKS-1][0:DIM-1];
    integer block_index;
    integer dimension;

    always #5 clk = ~clk;

    heterodecode_fpga_top #(
        .DIM(DIM),
        .NUM_BLOCKS(NUM_BLOCKS),
        .MAX_K(MAX_K),
        .DATA_WIDTH(DATA_WIDTH),
        .SCORE_WIDTH(SCORE_WIDTH),
        .ID_WIDTH(ID_WIDTH)
    ) dut (
        .clk(clk),
        .rst_n(rst_n),
        .load_valid(load_valid),
        .load_is_query(load_is_query),
        .load_block_id(load_block_id),
        .load_dimension(load_dimension),
        .load_data(load_data),
        .start(start),
        .requested_k(requested_k),
        .busy(busy),
        .done(done),
        .selected_ids_flat(selected_ids_flat),
        .selected_scores_flat(selected_scores_flat),
        .selected_count(selected_count),
        .cycle_count(cycle_count),
        .bytes_read(bytes_read)
    );

    task automatic load_scalar(
        input logic is_query,
        input integer block_id,
        input integer dim_id,
        input integer value
    );
        begin
            @(negedge clk);
            load_valid = 1'b1;
            load_is_query = is_query;
            load_block_id = block_id[ID_WIDTH-1:0];
            load_dimension = dim_id[$clog2(DIM)-1:0];
            load_data = value[DATA_WIDTH-1:0];
            @(negedge clk);
            load_valid = 1'b0;
        end
    endtask

    initial begin
        query[0] = 1;
        query[1] = 2;
        query[2] = 3;
        query[3] = 4;

        summaries[0][0] = 1;  summaries[0][1] = 1;
        summaries[0][2] = 1;  summaries[0][3] = 1;
        summaries[1][0] = 4;  summaries[1][1] = 3;
        summaries[1][2] = 2;  summaries[1][3] = 1;
        summaries[2][0] = -1; summaries[2][1] = -2;
        summaries[2][2] = -3; summaries[2][3] = -4;
        summaries[3][0] = 2;  summaries[3][1] = 0;
        summaries[3][2] = 2;  summaries[3][3] = 0;

        repeat (3) @(negedge clk);
        rst_n = 1'b1;

        for (dimension = 0; dimension < DIM; dimension = dimension + 1)
            load_scalar(1'b1, 0, dimension, query[dimension]);

        for (block_index = 0; block_index < NUM_BLOCKS; block_index = block_index + 1)
            for (dimension = 0; dimension < DIM; dimension = dimension + 1)
                load_scalar(
                    1'b0,
                    block_index,
                    dimension,
                    summaries[block_index][dimension]
                );

        @(negedge clk);
        start = 1'b1;
        @(negedge clk);
        start = 1'b0;

        wait (done);
        #1;
        if (selected_count !== 2)
            $fatal(1, "selected_count=%0d", selected_count);
        if (selected_ids_flat[0 +: ID_WIDTH] !== 1)
            $fatal(1, "rank0 id=%0d", selected_ids_flat[0 +: ID_WIDTH]);
        if ($signed(selected_scores_flat[0 +: SCORE_WIDTH]) !== 20)
            $fatal(1, "rank0 score=%0d", $signed(selected_scores_flat[0 +: SCORE_WIDTH]));
        if (selected_ids_flat[ID_WIDTH +: ID_WIDTH] !== 0)
            $fatal(1, "rank1 id=%0d", selected_ids_flat[ID_WIDTH +: ID_WIDTH]);
        if ($signed(selected_scores_flat[SCORE_WIDTH +: SCORE_WIDTH]) !== 10)
            $fatal(
                1,
                "rank1 score=%0d",
                $signed(selected_scores_flat[SCORE_WIDTH +: SCORE_WIDTH])
            );
        if (bytes_read !== 20)
            $fatal(1, "bytes_read=%0d", bytes_read);
        if (cycle_count !== 21)
            $fatal(1, "cycle_count=%0d", cycle_count);

        $display(
            "PASS ids=%0d,%0d scores=%0d,%0d cycles=%0d bytes=%0d",
            selected_ids_flat[0 +: ID_WIDTH],
            selected_ids_flat[ID_WIDTH +: ID_WIDTH],
            $signed(selected_scores_flat[0 +: SCORE_WIDTH]),
            $signed(selected_scores_flat[SCORE_WIDTH +: SCORE_WIDTH]),
            cycle_count,
            bytes_read
        );
        $finish;
    end
endmodule

