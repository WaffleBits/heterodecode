`timescale 1ns/1ps

module quantized_dot_product #(
    parameter integer DIM = 16,
    parameter integer DATA_WIDTH = 8,
    parameter integer ACC_WIDTH = 32
) (
    input  logic                              clk,
    input  logic                              rst_n,
    input  logic                              start,
    input  logic [DIM*DATA_WIDTH-1:0]         query_flat,
    input  logic [DIM*DATA_WIDTH-1:0]         key_flat,
    output logic                              busy,
    output logic                              done,
    output logic signed [ACC_WIDTH-1:0]       score,
    output logic [31:0]                       cycle_count
);
    localparam integer INDEX_WIDTH = (DIM <= 1) ? 1 : $clog2(DIM);

    logic [INDEX_WIDTH-1:0] index;
    logic signed [ACC_WIDTH-1:0] accumulator;
    logic signed [DATA_WIDTH-1:0] query_value;
    logic signed [DATA_WIDTH-1:0] key_value;
    logic signed [(2*DATA_WIDTH)-1:0] product;

    always_comb begin
        query_value = $signed(query_flat[index*DATA_WIDTH +: DATA_WIDTH]);
        key_value = $signed(key_flat[index*DATA_WIDTH +: DATA_WIDTH]);
        product = query_value * key_value;
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            index <= '0;
            accumulator <= '0;
            score <= '0;
            busy <= 1'b0;
            done <= 1'b0;
            cycle_count <= '0;
        end else begin
            done <= 1'b0;
            if (start && !busy) begin
                index <= '0;
                accumulator <= '0;
                busy <= 1'b1;
                cycle_count <= '0;
            end else if (busy) begin
                cycle_count <= cycle_count + 1'b1;
                if (index == DIM - 1) begin
                    score <= accumulator + product;
                    busy <= 1'b0;
                    done <= 1'b1;
                end else begin
                    accumulator <= accumulator + product;
                    index <= index + 1'b1;
                end
            end
        end
    end
endmodule

