`timescale 1ns/1ps

module performance_counters (
    input  logic          clk,
    input  logic          rst_n,
    input  logic          clear,
    input  logic          active,
    input  logic          read_valid,
    input  logic [15:0]   read_bytes,
    input  logic          write_valid,
    input  logic [15:0]   write_bytes,
    output logic [31:0]   cycles,
    output logic [31:0]   bytes_read,
    output logic [31:0]   bytes_written
);
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            cycles <= '0;
            bytes_read <= '0;
            bytes_written <= '0;
        end else if (clear) begin
            cycles <= '0;
            bytes_read <= '0;
            bytes_written <= '0;
        end else begin
            if (active)
                cycles <= cycles + 1'b1;
            if (read_valid)
                bytes_read <= bytes_read + read_bytes;
            if (write_valid)
                bytes_written <= bytes_written + write_bytes;
        end
    end
endmodule

