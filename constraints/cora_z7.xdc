# =============================================================================
# cora_z7.xdc — Xilinx Design Constraints for Digilent Cora Z7
# =============================================================================
# Target:  Cora Z7-07S  (xc7z007sclg400-1) or Cora Z7-10 (xc7z010clg400-1)
# Tooling: Vivado 2022.x or later
#
# NOTES:
#  - The main clock (clk) comes from the Zynq PS FCLK_CLK0.
#    Timing is set via the PS IP configuration, not an XDC create_clock.
#    The constraint below is for user reference / override only.
#  - All PS-PL clocks are generated internally; no external clock pin needed.
#  - If adding external I/O (LEDs, buttons) uncomment the pin constraints.
# =============================================================================

# ---------------------------------------------------------------------------
# PS Fabric Clock (FCLK_CLK0 — 100 MHz nominal)
# Defined in the PS7 IP configuration; declared here for timing analysis.
# ---------------------------------------------------------------------------
# create_clock -name fclk0 -period 10.000 [get_pins PS7_i/FCLKCLK[0]]

# ---------------------------------------------------------------------------
# Timing constraints: AXI interfaces
# The AXI4-Lite and AXI4 paths are fully registered.
# Default Vivado timing analysis handles inter-module paths.
# Set a 10 ns (100 MHz) constraint on the main clock domain.
# ---------------------------------------------------------------------------
# create_clock -period 10.000 -name clk [get_ports clk]  # Only for standalone sim

# ---------------------------------------------------------------------------
# False paths: reset is asynchronous assert / synchronous deassert.
# ---------------------------------------------------------------------------
# set_false_path -from [get_ports rst_n]

# ---------------------------------------------------------------------------
# Cora Z7 GPIO — LEDs (uncomment if connecting LED status signals)
# Pin assignments from Cora Z7 reference manual
# ---------------------------------------------------------------------------
# set_property -dict {PACKAGE_PIN N15 IOSTANDARD LVCMOS33} [get_ports {led[0]}]
# set_property -dict {PACKAGE_PIN G17 IOSTANDARD LVCMOS33} [get_ports {led[1]}]

# Done signal to LED0 (optional)
# set_property -dict {PACKAGE_PIN N15 IOSTANDARD LVCMOS33} [get_ports irq_done]

# ---------------------------------------------------------------------------
# Cora Z7 — RGB LED (optional debug)
# ---------------------------------------------------------------------------
# set_property -dict {PACKAGE_PIN L15 IOSTANDARD LVCMOS33} [get_ports rgb_led_r]
# set_property -dict {PACKAGE_PIN G17 IOSTANDARD LVCMOS33} [get_ports rgb_led_g]
# set_property -dict {PACKAGE_PIN N15 IOSTANDARD LVCMOS33} [get_ports rgb_led_b]

# ---------------------------------------------------------------------------
# Bitstream configuration
# ---------------------------------------------------------------------------
set_property BITSTREAM.GENERAL.COMPRESS TRUE [current_design]
set_property CONFIG_VOLTAGE 3.3 [current_design]
set_property CFGBVS VCCO [current_design]

# ---------------------------------------------------------------------------
# Pblock: optional floorplanning — constrain PL logic to lower half
# (Helps meet timing on Z7-07S with limited resources)
# ---------------------------------------------------------------------------
# create_pblock pblock_accel
# add_cells_to_pblock [get_pblocks pblock_accel] [get_cells -quiet [list u_conv u_dma u_axi_master]]
# resize_pblock [get_pblocks pblock_accel] -add {SLICE_X0Y0:SLICE_X49Y49}
# resize_pblock [get_pblocks pblock_accel] -add {RAMB36_X0Y0:RAMB36_X1Y9}
# resize_pblock [get_pblocks pblock_accel] -add {DSP48_X0Y0:DSP48_X1Y19}
