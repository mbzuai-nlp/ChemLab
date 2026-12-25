#pragma once

#include "CoreMinimal.h"
#include "Kismet/BlueprintFunctionLibrary.h"
#include "ChemCaptureLibrary.generated.h"

class UTextureRenderTarget2D;
class USceneCaptureComponent2D;

/**
 * Batched rendering for the ChemLab renderer.
 *
 * RenderMultiView: ONE scene renderer (one FSceneViewFamily) with N views; view i renders into
 * tile i of the atlas render target (TilesX tiles per row, TileRes x TileRes each). This is the
 * engine's split-screen / multi-view path: scene update, GPU-scene, shadow maps of local lights,
 * Lumen scene/surface cache are shared by all views; only per-view passes scale with N.
 * Each view keeps its own persistent view state (TSR / Lumen history), like a SceneCapture with
 * bAlwaysPersistRenderingState.
 *
 * CaptureAll: the baseline - N independent SceneCapture renderers, but called from one C++ loop
 * (no per-capture Python cost).
 *
 * Timing: both functions put a GPU timestamp query before and after their work and return the
 * GPU time in ms when Sync is true (they then also block until the GPU is idle), else -1.
 */
UCLASS()
class CHEMCAPTURE_API UChemCaptureLibrary : public UBlueprintFunctionLibrary
{
	GENERATED_BODY()
public:
	/** Mode: 0 = Lumen GI + Lumen reflections, 1 = raster (no dynamic GI, screen-space reflections + SSAO). */
	UFUNCTION(BlueprintCallable, Category = "ChemCapture", meta = (WorldContext = "WorldContextObject"))
	static float RenderMultiView(UObject* WorldContextObject, UTextureRenderTarget2D* Atlas, const TArray<FTransform>& Poses,
		float FOVDeg, int32 TileRes, int32 TilesX, float ExposureBias, int32 Mode, bool Sync);

	UFUNCTION(BlueprintCallable, Category = "ChemCapture")
	static float CaptureAll(const TArray<USceneCaptureComponent2D*>& Captures, bool Sync);

	/** Drop the persistent per-view states (call between benchmark points). */
	UFUNCTION(BlueprintCallable, Category = "ChemCapture")
	static void ResetViewStates();

	/** Finish shader / asset / distance-field compilation and stream all textures + meshes in (call before timing). */
	UFUNCTION(BlueprintCallable, Category = "ChemCapture")
	static void WaitForAssets(float StreamTimeoutS);

	/** Flush render commands and wait for the GPU. */
	UFUNCTION(BlueprintCallable, Category = "ChemCapture")
	static void SyncGPU();

	/** Run a console command (cvar) in the given world, e.g. "r.Lumen.HardwareRayTracing 1". */
	UFUNCTION(BlueprintCallable, Category = "ChemCapture", meta = (WorldContext = "WorldContextObject"))
	static void Exec(UObject* WorldContextObject, const FString& Command);

	/** Capture each colour capture (final colour LDR into an RGBA8 target) and each depth capture (scene depth, cm, into an
	 * RGBA32F target), read the pixels back and write <OutPrefix>_<i>.rgb (H*W*3 uint8, RGB row-major) and <OutPrefix>_<i>.d16
	 * (H*W uint16 little-endian, depth * DepthToMM, 0 where depth <= 0 or the value does not fit uint16 or exceeds MaxDepthMM).
	 * DepthCaps may be empty or hold nullptr entries (no depth for that camera).  Returns "ok <ms capture> <ms readback>" or "error ...". */
	UFUNCTION(BlueprintCallable, Category = "ChemCapture")
	static FString CaptureRGBD(const TArray<USceneCaptureComponent2D*>& ColorCaps, const TArray<USceneCaptureComponent2D*>& DepthCaps,
		const FString& OutPrefix, float DepthToMM, float MaxDepthMM);

	/** Process the pending sky light captures / cubemap convolutions and reflection captures of the world NOW (the
	 * render server's blocking loop never ticks the engine, and the tick is where UE normally does this).  Call after changing a
	 * sky light (set_cubemap / recapture_sky). */
	UFUNCTION(BlueprintCallable, Category = "ChemCapture", meta = (WorldContext = "WorldContextObject"))
	static void UpdateSkyCaptures(UObject* WorldContextObject);

	/** Number of shader compile jobs still queued or running (0 = every requested material shader map is ready).  The render
	 * server's loop never ticks the engine, and the tick is where compiled shader maps are normally picked up: call WaitForAssets
	 * when this is not 0, else materials whose shaders were requested by a capture stay on the default (world-grid) material. */
	UFUNCTION(BlueprintCallable, Category = "ChemCapture")
	static int32 ShaderJobsRemaining();

	/** RHI video memory stats in MB: [total graphics memory, used (allocated) local memory]. */
	UFUNCTION(BlueprintCallable, Category = "ChemCapture")
	static TArray<float> GpuMemoryMB();
};
