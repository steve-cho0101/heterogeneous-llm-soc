# FPGA: AWS F2

The SoC behind AWS's shell, and the program on the F2 machine that runs it.
**Simulated only: not yet built in Vivado or run on an FPGA.**

| Folder | |
|---|---|
| `rtl/` | `cl_soc.sv` (AWS's top level), `f2_soc.sv` (SoC, clock crossings), `f2_mem.sv` (host and SoC onto one DDR port), `f2_regs.sv`, `soc_clk.sv` |
| `host/` | `soc_host.c` loads program and model, starts the SoC, prints its output; `f2_aws.c` talks to the FPGA through AWS's SDK |
| `sim/` | Mocks of the shell, DDR controller and clock block for Verilator |
| `vivado/` | Vivado script and constraints, `prepare.sh` lays them out for AWS's build |

## In simulation (free)

```
make f2-test                        # clock ratios, slow DDR, restarts, the SoC's tests: ~80 s
make f2-sim LLM_MODEL=stories15M    # the model through the wrapper, checked: ~20 s
```

`SOC_DIV=20.0` sets the SoC clock (1000 MHz / SOC_DIV, so 50 MHz). `HALF=1` runs at half of it.

## On AWS (paid)

Prices are us-east-1 figures from third-party sites, hours are guesses: check AWS's pages first.

| Step | Machine | Cost |
|---|---|---:|
| 1. Synthesis: does it fit, what clock? | r7a.2xlarge, ~$0.61/h | ~$1.2 |
| 2. Place and route | same, ~4 h | ~$2.4 |
| 3. Run | f2.6xlarge, ~$1.98/h, 1 h | ~$2.0 |
| Disk | 150 GB, 2 days | ~$0.8 |

**Before starting anything**

- Budget alert at $5 (AWS Billing, Budgets).
- Quota "Running On-Demand F instances" of at least 24 vCPUs. New accounts may have 0; a raise is free but can take days.
- On every machine, first command: `sudo shutdown -h +300` (stops it in 5 hours). Check that its shutdown behavior is "stop".
- A forgotten f2.6xlarge costs about $48 a day.

### 1. Synthesis only

On the FPGA Developer AMI (Ubuntu 24.04, Vivado included), in `tmux`:

```
git clone https://github.com/aws/aws-fpga.git && git -C aws-fpga checkout c067141
git clone --recurse-submodules https://github.com/steve-cho0101/heterogeneous-llm-soc.git
cd aws-fpga && source hdk_setup.sh && cd ../heterogeneous-llm-soc
eval $(fpga/vivado/prepare.sh 20.0)          # sets CL_DIR
cd $CL_DIR/build/scripts
./aws_build_dcp_from_cl.py -c cl_soc --no-encrypt -f SynthCL
```

Read `../reports/*post_synth_*.rpt` before going on:

| Report | Go on if |
|---|---|
| `util` | LUTs, block RAM and DSPs each below about 60% |
| `clocks` | `clk_main_a0` 4 ns, the SoC's fast clock 20 ns, half 40 ns |
| `timing` | The fast clock has several ns to spare: routing takes more than synthesis assumes |
| `cdc` | No critical crossing in our logic (AWS's DDR controller has its own) |
| `exceptions` | The four `set_max_delay` lines are there, none ignored |

If the fast clock is short, run `prepare.sh` with a larger number (25.0: 40 MHz).

### 2. Place and route, then the image

```
./aws_build_dcp_from_cl.py -c cl_soc --no-encrypt; sudo shutdown -h now
```

- `../checkpoints/*.Developer_CL.tar` is the result.
- A `VIOLATED` checkpoint is still usable if only the fast clock's setup fails
  (`../reports/*post_route_timing.rpt`): run with `-2`, at half the clock.
  A hold failure, or one on `clk_main_a0`, needs a new build.

Turn it into a loadable image (free, can take hours, needs no machine):

```
$AWS_FPGA_REPO_DIR/hdk/scripts/create_afi.py --non-interactive --region us-east-1 --name cl_soc \
  --description "LLM SoC" --dcp-path <the tar> --bucket <yours> --create-bucket \
  --dcp-s3-path dcp --logs-s3-path logs --poll-interval 0
aws ec2 describe-fpga-images --fpga-image-ids <afi-...>       # until "available"
```

### 3. Run

Start the F2 only once the image is available. Program and model come from this
computer, so the F2 needs no RISC-V compiler:

```
make f2-sim LLM_MODEL=stories15M            # here: writes both files, and says which
scp build/sw/llm_vpu.hex build/llm/<image>.img <F2>:
```

On the F2:

```
cd aws-fpga && source sdk_setup.sh          # cloned as above
make -C ../heterogeneous-llm-soc/fpga/host
sudo fpga-load-local-image -S 0 -I <agfi-...>
sudo ../heterogeneous-llm-soc/fpga/host/soc_host -m -v -c ~/run.out ~/llm_vpu.hex ~/<image>.img > ~/run.log
```

Copy `run.log` and `run.out` back, check them against the reference, stop the F2:

```
python3 scripts/llm_report.py run.log run.out build/llm/<image>.expected
```

`soc_host` prints the measured SoC clock. Tokens per second = clock / cycles per token.
