"""Generate a deterministic native Xcode project on Linux or macOS, no XcodeGen required."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
objects = {}
def ident(name): return hashlib.sha1(name.encode()).hexdigest()[:24].upper()
def q(value): return json.dumps(str(value))
def add(name, body):
    key=ident(name); objects[key]=body; return key

def make():
    project=ident('project'); target=ident('target'); product=ident('product')
    sources=[]; resources=[]; refs=[]
    def file(path, kind, phase=None):
        ref=add('file:'+path, '{isa = PBXFileReference; lastKnownFileType = '+kind+'; path = '+q(path)+'; sourceTree = SOURCE_ROOT;}')
        refs.append(ref)
        if phase is not None:
            phase.append(add('build:'+path,'{isa = PBXBuildFile; fileRef = '+ref+';}'))
        return ref
    for p in sorted((ROOT/'MI').rglob('*')):
        if p.suffix in ('.swift','.m','.h') and 'Resources' not in p.parts:
            file(str(p.relative_to(ROOT)),{'.swift':'sourcecode.swift','.m':'sourcecode.c.objc','.h':'sourcecode.c.h'}[p.suffix], sources if p.suffix != '.h' else None)
    file('MI/Resources/Navigation','folder',resources)
    file('MI/Resources/Assets.xcassets','folder.assetcatalog',resources)
    file('MI/Resources/PrivacyInfo.xcprivacy','text.xml',resources)
    file('MI/Info.plist','text.plist.xml')
    file('MI/MI.entitlements','text.plist.entitlements')
    python=file('Vendor/Python.xcframework','wrapper.xcframework')
    linkpython=add('linkpython','{isa = PBXBuildFile; fileRef = '+python+';}')
    embedpython=add('embedpython','{isa = PBXBuildFile; fileRef = '+python+'; settings = {ATTRIBUTES = (CodeSignOnCopy, RemoveHeadersOnCopy);};}')
    spm=add('spm','{isa = XCRemoteSwiftPackageReference; repositoryURL = "https://github.com/microsoft/onnxruntime-swift-package-manager"; requirement = {kind = exactVersion; version = 1.20.0;};}')
    ort=add('ort','{isa = XCSwiftPackageProductDependency; package = '+spm+'; productName = onnxruntime;}')
    linkort=add('linkort','{isa = PBXBuildFile; productRef = '+ort+';}')
    add('product','{isa = PBXFileReference; explicitFileType = wrapper.application; path = MI.app; sourceTree = BUILT_PRODUCTS_DIR;}')
    products=add('products','{isa = PBXGroup; children = ('+product+',); name = Products; sourceTree = "<group>";}')
    group=add('mainGroup','{isa = PBXGroup; children = ('+','.join(refs+[products])+',); sourceTree = "<group>";}')
    def phase(name,kind,files):
        return add(name,'{isa = '+kind+'; buildActionMask = 2147483647; files = ('+','.join(files)+',); runOnlyForDeploymentPostprocessing = 0;}')
    src=phase('sources','PBXSourcesBuildPhase',sources)
    res=phase('resources','PBXResourcesBuildPhase',resources)
    frameworks=phase('frameworks','PBXFrameworksBuildPhase',[linkpython,linkort])
    embed=add('embed','{isa = PBXCopyFilesBuildPhase; buildActionMask = 2147483647; dstPath = ""; dstSubfolderSpec = 10; files = ('+embedpython+',); name = "Embed Python"; runOnlyForDeploymentPostprocessing = 0;}')
    script='set -e\n"${PYTHON_BUILD_EXECUTABLE:-python3}" "$PROJECT_DIR/scripts/package_python.py"\n'
    pack=add('pack','{isa = PBXShellScriptBuildPhase; alwaysOutOfDate = 1; buildActionMask = 2147483647; files = (); inputPaths = (); outputPaths = (); name = "Package Python extensions"; runOnlyForDeploymentPostprocessing = 0; shellPath = /bin/sh; shellScript = '+q(script)+';}')
    configs=[]; projectconfigs=[]
    base=dict(PRODUCT_BUNDLE_IDENTIFIER='com.offlinedrive.console',PRODUCT_NAME='$(TARGET_NAME)',SWIFT_VERSION='5.0',
      IPHONEOS_DEPLOYMENT_TARGET='17.0',SDKROOT='iphoneos',SUPPORTED_PLATFORMS='iphoneos iphonesimulator',
      TARGETED_DEVICE_FAMILY='1',INFOPLIST_FILE='MI/Info.plist',GENERATE_INFOPLIST_FILE='NO',
      CODE_SIGN_ENTITLEMENTS='MI/MI.entitlements',CODE_SIGN_STYLE='Automatic',
      SWIFT_OBJC_BRIDGING_HEADER='MI/Bridge/MI-Bridging-Header.h',CLANG_ENABLE_MODULES='YES',CLANG_ENABLE_OBJC_ARC='YES',
      ENABLE_USER_SCRIPT_SANDBOXING='NO',ENABLE_BITCODE='NO',ONLY_ACTIVE_ARCH='YES',
      LD_RUNPATH_SEARCH_PATHS='$(inherited) @executable_path/Frameworks',
      FRAMEWORK_SEARCH_PATHS='$(inherited) $(BUILT_PRODUCTS_DIR) $(PROJECT_DIR)/Vendor',
      MARKETING_VERSION='1.1.0',CURRENT_PROJECT_VERSION='2',ASSETCATALOG_COMPILER_APPICON_NAME='AppIcon')
    for name in ('Debug','Release'):
        values=dict(base,SWIFT_OPTIMIZATION_LEVEL='-Onone' if name=='Debug' else '-O',GCC_OPTIMIZATION_LEVEL='0' if name=='Debug' else 's')
        configs.append(add('config:'+name,'{isa = XCBuildConfiguration; name = '+name+'; buildSettings = {'+' '.join(k+' = '+q(v)+';' for k,v in values.items())+'};}'))
        projectconfigs.append(add('projectconfig:'+name,'{isa = XCBuildConfiguration; name = '+name+'; buildSettings = {CLANG_ENABLE_MODULES = YES;};}'))
    def configlist(name,items): return add(name,'{isa = XCConfigurationList; buildConfigurations = ('+','.join(items)+',); defaultConfigurationIsVisible = 0; defaultConfigurationName = Release;}')
    cfg=configlist('targetconfigs',configs); pcfg=configlist('projectconfigs',projectconfigs)
    add('target','{isa = PBXNativeTarget; buildConfigurationList = '+cfg+'; buildPhases = ('+','.join([src,frameworks,res,embed,pack])+',); buildRules = (); dependencies = (); name = MI; packageProductDependencies = ('+ort+',); productName = MI; productReference = '+product+'; productType = "com.apple.product-type.application";}')
    add('project','{isa = PBXProject; attributes = {LastUpgradeCheck = 1600;}; buildConfigurationList = '+pcfg+'; compatibilityVersion = "Xcode 14.0"; developmentRegion = en; hasScannedForEncodings = 0; knownRegions = (en,Base); mainGroup = '+group+'; productRefGroup = '+products+'; projectDirPath = ""; projectRoot = ""; packageReferences = ('+spm+',); targets = ('+target+',);}')
    dest=ROOT/'MI.xcodeproj'; dest.mkdir(exist_ok=True)
    text='// !$*UTF8*$!\n{archiveVersion = 1; classes = {}; objectVersion = 56; objects = {\n'
    text+='\n'.join(k+' = '+v+';' for k,v in objects.items())
    (dest/'project.pbxproj').write_text(text+'\n}; rootObject = '+project+';}\n')
    schemes=dest/'xcshareddata/xcschemes'; schemes.mkdir(parents=True,exist_ok=True)
    (schemes/'MI.xcscheme').write_text('''<?xml version="1.0" encoding="UTF-8"?>
<Scheme LastUpgradeVersion="1600" version="1.3">
<BuildAction parallelizeBuildables="YES" buildImplicitDependencies="YES"><BuildActionEntries>
<BuildActionEntry buildForRunning="YES" buildForProfiling="YES" buildForArchiving="YES" buildForAnalyzing="YES" buildForTesting="NO">
<BuildableReference BuildableIdentifier="primary" BlueprintIdentifier="'''+target+'''" BuildableName="MI.app" BlueprintName="MI" ReferencedContainer="container:MI.xcodeproj"/>
</BuildActionEntry></BuildActionEntries></BuildAction>
<LaunchAction buildConfiguration="Debug" selectedDebuggerIdentifier="Xcode.DebuggerFoundation.Debugger.LLDB" selectedLauncherIdentifier="Xcode.IDEFoundation.Launcher.LLDB" launchStyle="0" useCustomWorkingDirectory="NO" ignoresPersistentStateOnLaunch="NO" debugDocumentVersioning="YES" allowLocationSimulation="NO">
<BuildableProductRunnable runnableDebuggingMode="0"><BuildableReference BuildableIdentifier="primary" BlueprintIdentifier="'''+target+'''" BuildableName="MI.app" BlueprintName="MI" ReferencedContainer="container:MI.xcodeproj"/></BuildableProductRunnable></LaunchAction>
<ArchiveAction buildConfiguration="Release" revealArchiveInOrganizer="YES"/>
</Scheme>\n''')
    print('Generated',dest)

if __name__=='__main__': make()
