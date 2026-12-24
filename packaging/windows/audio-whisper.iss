; Inno Setup recipe for audio-whisper. Windows behaviour NOT_LIVE_VERIFIED.
#define MyAppName "audio-whisper"
#define MyAppVersion "2.0.0"
#define MyAppExeName "audio-whisper.exe"
#define SourceDir "..\build\pyinstaller\dist\audio-whisper"

[Setup]
AppId={{8A9D3F2E-6C41-4B7A-9E4D-2F6A1B7C9D02}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
DefaultDirName={autopf}\audio-whisper
DefaultGroupName=audio-whisper
UninstallDisplayIcon={app}\{#MyAppExeName}
OutputDir=..\build\installer
OutputBaseFilename=audio-whisper-{#MyAppVersion}-setup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
ArchitecturesInstallIn64BitMode=x64compatible

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Shortcuts:"

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
; Optional offline model bundle created by build.ps1 -WithModels.
#if FileExists(AddBackslash(SourcePath) + "..\build\models")
Source: "..\build\models\*"; DestDir: "{app}\models"; Flags: ignoreversion recursesubdirs createallsubdirs
#endif

[Icons]
Name: "{group}\audio-whisper"; Filename: "{app}\{#MyAppExeName}"
Name: "{group}\Uninstall audio-whisper"; Filename: "{uninstallexe}"
Name: "{autodesktop}\audio-whisper"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "Launch audio-whisper"; Flags: nowait postinstall skipifsilent
