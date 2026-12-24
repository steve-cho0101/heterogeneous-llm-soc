# On the F2 instance, after `source sdk_setup.sh` in the AWS kit: make
CFLAGS := -std=gnu11 -O2 -Wall -Wextra -I. -I../../sw/llm -I$(SDK_DIR)/userspace/include

soc_host: soc_host.c f2_aws.c f2.h
	$(if $(SDK_DIR),,$(error SDK_DIR is not set: source sdk_setup.sh in the AWS kit first))
	$(CC) $(CFLAGS) -o $@ soc_host.c f2_aws.c -lfpga_mgmt
