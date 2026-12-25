/* suite_nocard.c: "there is no card here".  Built twice, under the driver's own names (sonames libcuda.so.1 and libnvidia-ml.so.1), and loaded first: whoever asks for the
 * driver gets this one.  No test needs a card, but importing warp (isaaclab, matterix_tasks) asks the driver, and beside sixty simulators that took 10 to 140 s (12-23). */
#ifdef NVML
int nvmlInit_v2(void) { return 9; }                                              /* NVML_ERROR_DRIVER_NOT_LOADED */
int nvmlInit(void) { return 9; }
int nvmlInitWithFlags(unsigned f) { (void)f; return 9; }
int nvmlShutdown(void) { return 1; }
#else
int cuInit(unsigned flags) { (void)flags; return 100; }                          /* CUDA_ERROR_NO_DEVICE */
int cuDriverGetVersion(int *v) { if (v) *v = 0; return 100; }
int cuDeviceGetCount(int *n) { if (n) *n = 0; return 100; }
#endif
