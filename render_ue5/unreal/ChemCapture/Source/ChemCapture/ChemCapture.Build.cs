using UnrealBuildTool;

public class ChemCapture : ModuleRules
{
	public ChemCapture(ReadOnlyTargetRules Target) : base(Target)
	{
		PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
		PublicDependencyModuleNames.AddRange(new string[] { "Core", "CoreUObject", "Engine" });
		PrivateDependencyModuleNames.AddRange(new string[] { "RenderCore", "Renderer", "RHI" });
		if (Target.bBuildEditor) { PrivateDependencyModuleNames.AddRange(new string[] { "UnrealEd" }); }
		PrivateDependencyModuleNames.AddRange(new string[] { });
	}
}
