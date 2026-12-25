#include "ChemCaptureLibrary.h"

#include "CanvasTypes.h"
#include "Components/SceneCaptureComponent2D.h"
#include "Components/SkyLightComponent.h"
#include "Components/ReflectionCaptureComponent.h"
#include "Engine/Engine.h"
#include "Engine/TextureRenderTarget2D.h"
#include "Engine/World.h"
#include "LegacyScreenPercentageDriver.h"
#include "RHI.h"
#include "RHICommandList.h"
#include "RenderingThread.h"
#include "RendererInterface.h"
#include "SceneInterface.h"
#include "SceneTypes.h"
#include "SceneView.h"
#include "SceneViewExtension.h"
#include "TextureResource.h"
#include "DynamicRHI.h"
#include "EngineModule.h"
#include "GameFramework/WorldSettings.h"
#include "RHIStats.h"
#include "ShaderCompiler.h"
#include "AssetCompilingManager.h"
#include "ContentStreaming.h"
#include "DistanceFieldAtlas.h"
#include "Misc/FileHelper.h"
#include "HAL/PlatformTime.h"

namespace
{
	TArray<TUniquePtr<FSceneViewStateReference>> GViewStates;

	struct FGpuTimer
	{
		FRenderQueryRHIRef Q0, Q1;
		bool bOn = false;
		void Begin(bool bSync)
		{
			bOn = bSync;
			if (!bOn) { return; }
			ENQUEUE_RENDER_COMMAND(ChemCaptureT0)([this](FRHICommandListImmediate& RHICmdList)
			{
				Q0 = RHICreateRenderQuery(RQT_AbsoluteTime);
				Q1 = RHICreateRenderQuery(RQT_AbsoluteTime);
				RHICmdList.EndRenderQuery(Q0);
			});
		}
		float End()
		{
			if (!bOn) { return -1.f; }
			float Ms = -1.f;
			ENQUEUE_RENDER_COMMAND(ChemCaptureT1)([this, &Ms](FRHICommandListImmediate& RHICmdList)
			{
				RHICmdList.EndRenderQuery(Q1);
				RHICmdList.SubmitAndBlockUntilGPUIdle();
				uint64 T0 = 0, T1 = 0;
				const bool b0 = RHIGetRenderQueryResult(Q0, T0, true);
				const bool b1 = RHIGetRenderQueryResult(Q1, T1, true);
				if (b0 && b1 && T1 >= T0) { Ms = float(double(T1 - T0) / 1000.0); }  // results are in microseconds
				Q0.SafeRelease();
				Q1.SafeRelease();
			});
			FlushRenderingCommands();
			return Ms;
		}
	};
}

float UChemCaptureLibrary::RenderMultiView(UObject* WorldContextObject, UTextureRenderTarget2D* Atlas, const TArray<FTransform>& Poses,
	float FOVDeg, int32 TileRes, int32 TilesX, float ExposureBias, int32 Mode, bool Sync)
{
	UWorld* World = GEngine ? GEngine->GetWorldFromContextObject(WorldContextObject, EGetWorldErrorMode::LogAndReturnNull) : nullptr;
	if (!World || !World->Scene || !Atlas || Poses.Num() == 0 || TilesX <= 0)
	{
		return -2.f;
	}
	FTextureRenderTargetResource* RT = Atlas->GameThread_GetRenderTargetResource();
	if (!RT)
	{
		return -3.f;
	}
	const ERHIFeatureLevel::Type FL = World->GetFeatureLevel();
	while (GViewStates.Num() < Poses.Num())
	{
		TUniquePtr<FSceneViewStateReference> S = MakeUnique<FSceneViewStateReference>();
		S->Allocate(FL);
		GViewStates.Add(MoveTemp(S));
	}

	FGpuTimer Timer;
	Timer.Begin(Sync);

	FEngineShowFlags ShowFlags(ESFIM_Game);
	EngineShowFlagOverride(ESFIM_Game, VMI_Lit, ShowFlags, false);
	ShowFlags.SetMotionBlur(false);
	ShowFlags.SetScreenPercentage(false);

	FSceneViewFamilyContext ViewFamily(FSceneViewFamily::ConstructionValues(RT, World->Scene, ShowFlags)
		.SetTime(FGameTime::GetTimeSinceAppStart())
		.SetRealtimeUpdate(true));
	FSceneViewExtensionContext ExtCtx(World->Scene);
	ViewFamily.ViewExtensions = GEngine->ViewExtensions->GatherActiveExtensions(ExtCtx);
	for (const FSceneViewExtensionRef& Ext : ViewFamily.ViewExtensions)
	{
		Ext->SetupViewFamily(ViewFamily);
	}
	ViewFamily.SceneCaptureSource = SCS_FinalColorLDR;

	const float HalfFov = FMath::DegreesToRadians(FOVDeg) * 0.5f;
	const FMatrix Proj = FReversedZPerspectiveMatrix(HalfFov, HalfFov, 1.0f, 1.0f, GNearClippingPlane, GNearClippingPlane);
	const FMatrix Swizzle(FPlane(0, 0, 1, 0), FPlane(1, 0, 0, 0), FPlane(0, 1, 0, 0), FPlane(0, 0, 0, 1));

	for (int32 i = 0; i < Poses.Num(); ++i)
	{
		const int32 X = (i % TilesX) * TileRes;
		const int32 Y = (i / TilesX) * TileRes;
		const FVector Loc = Poses[i].GetLocation();
		const FRotator Rot = Poses[i].Rotator();

		FSceneViewInitOptions Opt;
		Opt.SetViewRectangle(FIntRect(X, Y, X + TileRes, Y + TileRes));
		Opt.ViewFamily = &ViewFamily;
		Opt.ViewLocation = Loc;
		Opt.ViewRotation = Rot;
		Opt.ViewOrigin = Loc;
		Opt.ViewRotationMatrix = FInverseRotationMatrix(Rot) * Swizzle;
		Opt.ProjectionMatrix = Proj;
		Opt.FOV = FOVDeg;
		Opt.DesiredFOV = FOVDeg;
		Opt.BackgroundColor = FLinearColor::Black;
		Opt.SceneViewStateInterface = GViewStates[i]->GetReference();
		Opt.bIsSceneCapture = false;  // treated like game / split-screen views
		Opt.WorldToMetersScale = World->GetWorldSettings() ? World->GetWorldSettings()->WorldToMeters : 100.f;

		FSceneView* View = new FSceneView(Opt);
		ViewFamily.Views.Add(View);
		View->StartFinalPostprocessSettings(Loc);
		FFinalPostProcessSettings& PP = View->FinalPostProcessSettings;
		PP.AutoExposureMethod = AEM_Manual;
		PP.AutoExposureApplyPhysicalCameraExposure = 0;
		PP.AutoExposureBias = ExposureBias;
		PP.MotionBlurAmount = 0.f;
		PP.VignetteIntensity = 0.f;
		if (Mode == 0)
		{
			PP.DynamicGlobalIlluminationMethod = EDynamicGlobalIlluminationMethod::Lumen;
			PP.ReflectionMethod = EReflectionMethod::Lumen;
		}
		else
		{
			PP.DynamicGlobalIlluminationMethod = EDynamicGlobalIlluminationMethod::None;
			PP.ReflectionMethod = EReflectionMethod::ScreenSpace;
		}
		View->EndFinalPostprocessSettings(Opt);
	}
	for (const FSceneView* V : ViewFamily.Views)
	{
		for (const FSceneViewExtensionRef& Ext : ViewFamily.ViewExtensions)
		{
			Ext->SetupView(ViewFamily, *const_cast<FSceneView*>(V));
		}
	}
	ViewFamily.SetScreenPercentageInterface(new FLegacyScreenPercentageDriver(ViewFamily, 1.0f));

	FCanvas Canvas(RT, nullptr, World, FL, FCanvas::CDM_DeferDrawing, 1.0f);
	Canvas.Clear(FLinearColor::Black);
	GetRendererModule().BeginRenderingViewFamily(&Canvas, &ViewFamily);
	return Timer.End();
}

float UChemCaptureLibrary::CaptureAll(const TArray<USceneCaptureComponent2D*>& Captures, bool Sync)
{
	FGpuTimer Timer;
	Timer.Begin(Sync);
	for (USceneCaptureComponent2D* C : Captures)
	{
		if (C)
		{
			C->CaptureScene();
		}
	}
	return Timer.End();
}

void UChemCaptureLibrary::ResetViewStates()
{
	FlushRenderingCommands();
	for (TUniquePtr<FSceneViewStateReference>& S : GViewStates)
	{
		S->Destroy();
	}
	GViewStates.Reset();
	FlushRenderingCommands();
}

void UChemCaptureLibrary::WaitForAssets(float StreamTimeoutS)
{
	FAssetCompilingManager::Get().FinishAllCompilation();
	if (GShaderCompilingManager)
	{
		GShaderCompilingManager->FinishAllCompilation();
	}
#if WITH_EDITOR
	if (GDistanceFieldAsyncQueue)
	{
		GDistanceFieldAsyncQueue->BlockUntilAllBuildsComplete();
	}
#endif
	IStreamingManager::Get().StreamAllResources(StreamTimeoutS);
	FlushRenderingCommands();
}

void UChemCaptureLibrary::SyncGPU()
{
	ENQUEUE_RENDER_COMMAND(ChemCaptureSync)([](FRHICommandListImmediate& RHICmdList)
	{
		RHICmdList.SubmitAndBlockUntilGPUIdle();
	});
	FlushRenderingCommands();
}

void UChemCaptureLibrary::Exec(UObject* WorldContextObject, const FString& Command)
{
	UWorld* World = GEngine ? GEngine->GetWorldFromContextObject(WorldContextObject, EGetWorldErrorMode::ReturnNull) : nullptr;
	if (GEngine)
	{
		GEngine->Exec(World, *Command);
	}
}

FString UChemCaptureLibrary::CaptureRGBD(const TArray<USceneCaptureComponent2D*>& ColorCaps, const TArray<USceneCaptureComponent2D*>& DepthCaps,
	const FString& OutPrefix, float DepthToMM, float MaxDepthMM)
{
	const double T0 = FPlatformTime::Seconds();
	for (USceneCaptureComponent2D* C : ColorCaps)
	{
		if (!C || !C->TextureTarget) { return TEXT("error: colour capture without a render target"); }
		C->CaptureScene();
	}
	for (USceneCaptureComponent2D* C : DepthCaps)
	{
		if (C && C->TextureTarget) { C->CaptureScene(); }
	}
	const double T1 = FPlatformTime::Seconds();
	for (int32 i = 0; i < ColorCaps.Num(); ++i)
	{
		FTextureRenderTargetResource* R = ColorCaps[i]->TextureTarget->GameThread_GetRenderTargetResource();
		if (!R) { return TEXT("error: no colour render target resource"); }
		TArray<FColor> Px;
		if (!R->ReadPixels(Px)) { return TEXT("error: colour ReadPixels failed"); }
		TArray<uint8> Out;
		Out.SetNumUninitialized(Px.Num() * 3);
		for (int32 k = 0; k < Px.Num(); ++k)
		{
			Out[3 * k] = Px[k].R;
			Out[3 * k + 1] = Px[k].G;
			Out[3 * k + 2] = Px[k].B;
		}
		if (!FFileHelper::SaveArrayToFile(Out, *FString::Printf(TEXT("%s_%d.rgb"), *OutPrefix, i))) { return TEXT("error: write rgb"); }
	}
	for (int32 i = 0; i < DepthCaps.Num(); ++i)
	{
		USceneCaptureComponent2D* C = DepthCaps[i];
		if (!C || !C->TextureTarget) { continue; }
		FTextureRenderTargetResource* R = C->TextureTarget->GameThread_GetRenderTargetResource();
		if (!R) { return TEXT("error: no depth render target resource"); }
		TArray<FLinearColor> Px;
		if (!R->ReadLinearColorPixels(Px)) { return TEXT("error: depth ReadLinearColorPixels failed"); }
		TArray<uint8> Out;
		Out.SetNumZeroed(Px.Num() * 2);
		for (int32 k = 0; k < Px.Num(); ++k)
		{
			const float Mm = Px[k].R * DepthToMM;
			const uint16 V = (Mm > 0.f && Mm <= MaxDepthMM && Mm < 65535.f) ? (uint16)FMath::RoundToInt(Mm) : (uint16)0;
			Out[2 * k] = (uint8)(V & 0xff);
			Out[2 * k + 1] = (uint8)(V >> 8);
		}
		if (!FFileHelper::SaveArrayToFile(Out, *FString::Printf(TEXT("%s_%d.d16"), *OutPrefix, i))) { return TEXT("error: write depth"); }
	}
	const double T2 = FPlatformTime::Seconds();
	return FString::Printf(TEXT("ok %.2f %.2f"), (T1 - T0) * 1e3, (T2 - T1) * 1e3);
}

void UChemCaptureLibrary::UpdateSkyCaptures(UObject* WorldContextObject)
{
	UWorld* World = GEngine ? GEngine->GetWorldFromContextObject(WorldContextObject, EGetWorldErrorMode::ReturnNull) : nullptr;
	if (!World) { return; }
	World->SendAllEndOfFrameUpdates();
	USkyLightComponent::UpdateSkyCaptureContents(World);
	UReflectionCaptureComponent::UpdateReflectionCaptureContents(World);
	FlushRenderingCommands();
}

int32 UChemCaptureLibrary::ShaderJobsRemaining()
{
	return GShaderCompilingManager ? GShaderCompilingManager->GetNumRemainingJobs() : 0;
}

TArray<float> UChemCaptureLibrary::GpuMemoryMB()
{
	FTextureMemoryStats S;
	RHIGetTextureMemoryStats(S);
	return { float(double(S.TotalGraphicsMemory) / 1048576.0), float(double(S.StreamingMemorySize + S.NonStreamingMemorySize) / 1048576.0),
		float(double(S.DedicatedVideoMemory) / 1048576.0) };
}
