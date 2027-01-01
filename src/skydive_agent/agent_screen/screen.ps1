# The helper agents' own screen: a second Windows session of the same user ("child session"), shown in a window.
# Without -Helper: that window. It asks for administrator approval once and starts this script again with -Helper, which
# turns child sessions on, starts worker.py inside, and puts everything back when the window closes.
# Keep this file ASCII: Windows PowerShell 5.1 would misread anything else. The words come from texts.json.
param(
  [string]$Dir, [int]$BrainPid, [string]$Python, [string]$Url,
  [switch]$Helper, [int]$ViewerPid, [string]$User, [string]$Sid, [string]$StartupFolder,
  [switch]$NoApproval  # for a check: connect at once, without the helper
)
$ErrorActionPreference = 'Stop'

# ------------------------------------------------------------------------------------------------ programs that start at sign-in
# They would all start a second time inside, and some do not survive that: a second Voicemeeter crashed the user's own.
# So they are switched off while the agents sign in, the way Task Manager does it, and on again right after.
$JournalKey = 'HKLM:\SOFTWARE\MiniSkydive\AgentScreen'  # only administrators can write there
$RestoreTask = 'MiniSkydive - switch startup programs back on'

# Undoes what the journal lists. Also runs on its own at the next start of Windows if the helper did not get to it.
$Restore = {
  $key = 'HKLM:\SOFTWARE\MiniSkydive\AgentScreen'
  if (-not (Test-Path $key)) { return }
  $journal = Get-ItemProperty $key
  $busy = Get-Process -Id $journal.Helper -ErrorAction SilentlyContinue
  if ($busy -and $busy.Id -ne $PID -and "$($busy.StartTime.Ticks)" -eq $journal.HelperStart) { return }  # it will do it itself
  $service = New-Object -ComObject Schedule.Service; $service.Connect(); $root = $service.GetFolder('\')
  $left = @()
  foreach ($line in $journal.Off) {
    $e = $line | ConvertFrom-Json
    try {
      if ($e.task) { $task = $root.GetTask($e.task); if (-not $task.Enabled) { $task.Enabled = $true }; continue }
      if (-not (Test-Path "Registry::$($e.hive)")) { throw 'this user has not signed in yet' }
      $k = Get-Item "Registry::$($e.key)" -ErrorAction SilentlyContinue
      if (-not $k -or ($k.GetValue($e.name) -join ',') -ne $e.now) { continue }  # changed by somebody else since
      if ($null -eq $e.was) { Remove-ItemProperty -LiteralPath $k.PSPath -Name $e.name }
      elseif ($e.kind -eq 'DWord') { Set-ItemProperty -LiteralPath $k.PSPath -Name $e.name -Value ([int]$e.was) -Type DWord }
      else { Set-ItemProperty -LiteralPath $k.PSPath -Name $e.name -Value ([byte[]]($e.was -split ',')) -Type Binary }
    } catch { if ($_.Exception.HResult -ne -2147024894) { $left += $line } }  # but not a task that has been deleted
  }
  if ($left) { Set-ItemProperty $key -Name Off -Value ([string[]]$left) -Type MultiString; return }
  Remove-Item $key
  try { $root.DeleteTask('MiniSkydive - switch startup programs back on', 0) } catch { }
}

function Get-StartupPrograms([string]$Hive, [string]$Classes, [string]$Folder) {
  $windows = 'Software\Microsoft\Windows\CurrentVersion'
  $off = '3,0,0,0,0,0,0,0,0,0,0,0'
  $common = [Environment]::GetFolderPath('CommonStartup')
  foreach ($place in @(
      @("$Hive\$windows\Run", $Hive, "$Hive\$windows\Explorer\StartupApproved\Run"),
      @("HKEY_LOCAL_MACHINE\$windows\Run", 'HKEY_LOCAL_MACHINE', "HKEY_LOCAL_MACHINE\$windows\Explorer\StartupApproved\Run"),
      @('HKEY_LOCAL_MACHINE\SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Run', 'HKEY_LOCAL_MACHINE', "HKEY_LOCAL_MACHINE\$windows\Explorer\StartupApproved\Run32"),
      @($Folder, $Hive, "$Hive\$windows\Explorer\StartupApproved\StartupFolder"),
      @($common, 'HKEY_LOCAL_MACHINE', "HKEY_LOCAL_MACHINE\$windows\Explorer\StartupApproved\StartupFolder"))) {
    $names = if ($place[0] -like 'HKEY*') { (Get-Item "Registry::$($place[0])" -ErrorAction SilentlyContinue).Property }
             else { Get-ChildItem -LiteralPath $place[0] -File -ErrorAction SilentlyContinue | Where-Object Name -ne 'desktop.ini' | ForEach-Object Name }
    $approved = Get-Item "Registry::$($place[2])" -ErrorAction SilentlyContinue
    foreach ($name in $names) {
      $was = if ($approved) { $approved.GetValue($name) }
      if ($was -and ($was[0] -band 1)) { continue }  # already off
      @{ hive = $place[1]; key = $place[2]; name = $name; kind = 'Binary'; now = $off; was = if ($was) { $was -join ',' } else { $null } }
    }
  }
  $apps = "Registry::$Classes\Local Settings\Software\Microsoft\Windows\CurrentVersion\AppModel\SystemAppData"
  foreach ($k in Get-ChildItem $apps -Recurse -Depth 1 -ErrorAction SilentlyContinue) {
    if ($k.GetValue('State') -eq 2 -and $null -ne $k.GetValue('UserEnabledStartupOnce')) {
      @{ hive = $Classes; key = $k.Name; name = 'State'; kind = 'DWord'; now = '1'; was = '2' }
    }
  }
  $service = New-Object -ComObject Schedule.Service; $service.Connect()
  $folders = New-Object Collections.Queue; $folders.Enqueue($service.GetFolder('\'))
  while ($folders.Count) {
    $f = $folders.Dequeue()
    foreach ($sub in $f.GetFolders(0)) { if ($sub.Path -ne '\Microsoft') { $folders.Enqueue($sub) } }
    foreach ($t in $f.GetTasks(1)) {
      # 9 = when somebody signs in, 11 = when a session is connected or unlocked
      if ($t.Enabled -and $t.Name -ne $RestoreTask -and @($t.Definition.Triggers | Where-Object { $_.Enabled -and $_.Type -in 9, 11 })) { @{ task = $t.Path } }
    }
  }
}

function Disable-StartupPrograms([object[]]$Programs) {
  if (-not (Test-Path $JournalKey)) { New-Item $JournalKey -Force | Out-Null }
  $left = (Get-ItemProperty $JournalKey).Off  # what could not be switched on again so far must not be forgotten
  Set-ItemProperty $JournalKey -Name Helper -Value $PID -Type DWord
  Set-ItemProperty $JournalKey -Name HelperStart -Value "$((Get-Process -Id $PID).StartTime.Ticks)"
  Set-ItemProperty $JournalKey -Name Off -Value ([string[]](@($left | Where-Object { $_ }) + @($Programs | ForEach-Object { $_ | ConvertTo-Json -Compress }))) -Type MultiString
  Register-RestoreTask
  $service = New-Object -ComObject Schedule.Service; $service.Connect(); $root = $service.GetFolder('\')
  foreach ($p in $Programs) {
    try {
      if ($p.task) { $root.GetTask($p.task).Enabled = $false; continue }
      if (-not (Test-Path "Registry::$($p.key)")) { New-Item "Registry::$($p.key)" -Force | Out-Null }
      $value = if ($p.kind -eq 'DWord') { [int]$p.now } else { [byte[]]($p.now -split ',') }
      Set-ItemProperty -LiteralPath "Registry::$($p.key)" -Name $p.name -Value $value -Type $p.kind
    } catch { Write-Log "could not switch off $($p.task)$($p.name): $($_.Exception.Message)" }
  }
}

function Register-RestoreTask {
  $service = New-Object -ComObject Schedule.Service; $service.Connect()
  $t = $service.NewTask(0)
  $t.Principal.UserId = 'S-1-5-18'; $t.Principal.LogonType = 5; $t.Principal.RunLevel = 1
  foreach ($type in 8, 9) { [void]$t.Triggers.Create($type) }  # at the start of Windows, and when somebody signs in
  $again = $t.Triggers.Create(1); $again.StartBoundary = (Get-Date).AddMinutes(5).ToString('s'); $again.Repetition.Interval = 'PT5M'  # should the helper be killed
  $t.Settings.DisallowStartIfOnBatteries = $false; $t.Settings.StopIfGoingOnBatteries = $false
  $a = $t.Actions.Create(0); $a.Path = 'powershell.exe'
  $a.Arguments = '-NoProfile -NonInteractive -WindowStyle Hidden -EncodedCommand ' + [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes("$Restore"))
  [void]$service.GetFolder('\').RegisterTaskDefinition($RestoreTask, $t, 6, $null, $null, 5)
}

function Write-Log([string]$Text) { Add-Content -LiteralPath "$Dir\screen.log" -Value ((Get-Date -Format 'HH:mm:ss ') + $Text) -Encoding UTF8 }

# ------------------------------------------------------------------------------------------------ as administrator
function Start-Helper {
  Add-Type -TypeDefinition @'
using System; using System.Runtime.InteropServices;
public class Wts {
  [DllImport("wtsapi32.dll", SetLastError=true)] public static extern bool WTSEnableChildSessions(bool on);
  [DllImport("wtsapi32.dll", SetLastError=true)] public static extern bool WTSIsChildSessionsEnabled(out bool on);
  [DllImport("wtsapi32.dll", SetLastError=true)] public static extern bool WTSGetChildSessionId(out uint id);
  [DllImport("wtsapi32.dll", SetLastError=true)] public static extern bool WTSLogoffSession(IntPtr srv, uint id, bool wait);
  [DllImport("kernel32.dll")] public static extern uint WTSGetActiveConsoleSessionId();
}
'@
  # Turned off and on again: the helper before this one may still be signing out and putting things back
  $turn = New-Object Threading.Mutex($false, "Global\MiniSkydive agents' screen")
  try { while (-not $turn.WaitOne(500)) { if (-not (Get-Process -Id $ViewerPid -ErrorAction SilentlyContinue)) { return } } }
  catch { if ($_.Exception.InnerException -isnot [Threading.AbandonedMutexException]) { throw } }  # it was killed; ours now
  $mine = (Get-Process -Id $PID).SessionId
  function Get-Child {  # 0 = none. Never the user's own session.
    $id = [uint32]0; if (-not [Wts]::WTSGetChildSessionId([ref]$id)) { return 0 }
    if ($id -eq 0 -or $id -eq [uint32]::MaxValue -or $id -eq $mine -or $id -eq [Wts]::WTSGetActiveConsoleSessionId()) { return 0 }
    $id
  }
  $services = 'UmRdpService', 'SessionEnv', 'TermService'
  $stopped = $services | Where-Object { (Get-Service $_).Status -eq 'Stopped' }
  $wasOn = $false; [void][Wts]::WTSIsChildSessionsEnabled([ref]$wasOn)
  $root = $null; $task = "MiniSkydive agents' screen"; $off = $false
  Write-Log "helper: child sessions on=$wasOn, stopped services=$($stopped -join ',')"
  try {
    & $Restore  # left over from a helper that did not get to it
    if (-not $wasOn -and -not [Wts]::WTSEnableChildSessions($true)) { throw "WTSEnableChildSessions: $([Runtime.InteropServices.Marshal]::GetLastWin32Error())" }
    if ((Get-Service TermService).Status -ne 'Running') { Start-Service TermService; Start-Sleep -Seconds 6 }  # it says it runs seconds before it answers
    $programs = @(Get-StartupPrograms "HKEY_USERS\$Sid" "HKEY_USERS\${Sid}_Classes" $StartupFolder)
    $off = $true; Disable-StartupPrograms $programs
    Write-Log "switched off for a moment: $(($programs | ForEach-Object { "$($_.task)$($_.name)" }) -join ', ')"
    Set-Content -LiteralPath "$Dir\enabled.flag" -Value 1
    $inside = 0; $since = $null
    while (Get-Process -Id $ViewerPid -ErrorAction SilentlyContinue) {
      Start-Sleep -Milliseconds 400
      if (-not $since -and (Test-Path "$Dir\login.flag")) { $since = Get-Date }
      if ($since -and -not $inside -and ((Get-Date) - $since).TotalSeconds -gt 3 -and ($inside = Get-Child)) {
        $service = New-Object -ComObject Schedule.Service; $service.Connect(); $root = $service.GetFolder('\')
        $t = $service.NewTask(0)
        $t.Principal.UserId = $User; $t.Principal.LogonType = 3; $t.Principal.RunLevel = 0
        $t.Settings.DisallowStartIfOnBatteries = $false; $t.Settings.StopIfGoingOnBatteries = $false; $t.Settings.ExecutionTimeLimit = 'PT0S'
        $a = $t.Actions.Create(0); $a.Path = $Python
        $a.Arguments = "`"$(Join-Path $PSScriptRoot 'worker.py')`" `"$Url`" $inside `"$Dir\worker.log`""
        # shortcut: a worker that crashes is not started again, the user closes the window and a new one opens. Restart it here if that happens
        [void]$root.RegisterTaskDefinition($task, $t, 6, $null, $null, 3).RunEx($null, 4, [int]$inside, $null)
        Write-Log "worker started in session $inside"
      }
      if ($off -and $since -and ((Get-Date) - $since).TotalSeconds -gt 90) { & $Restore; $off = $false; Write-Log 'startup programs are back on' }
    }
  } catch {
    Write-Log "ERROR $($_.Exception.Message) $($_.ScriptStackTrace)"
    Set-Content -LiteralPath "$Dir\failed.txt" -Value $_.Exception.Message -Encoding UTF8
  } finally {
    $ErrorActionPreference = 'Continue'
    $child = Get-Child
    if ($child) { Write-Log "sign out session ${child}: $([Wts]::WTSLogoffSession([IntPtr]::Zero, $child, $true))" }
    if ($off) { & $Restore; Write-Log 'startup programs are back on' }
    if ($root) { try { $root.DeleteTask($task, 0) } catch { Write-Log "task: $($_.Exception.Message)" } }
    if (-not $wasOn) { [void][Wts]::WTSEnableChildSessions($false) }
    foreach ($s in $services) { if ($s -in $stopped) { Stop-Service $s -Force -ErrorAction SilentlyContinue } }
    Write-Log "helper: done, services=$(($services | ForEach-Object { "$_=$((Get-Service $_).Status)" }) -join ',')"
  }
}

# ------------------------------------------------------------------------------------------------ the window
$ViewerCode = @'
using System; using System.Collections.Generic; using System.Diagnostics; using System.Drawing; using System.IO;
using System.Runtime.InteropServices; using System.Text; using System.Windows.Forms; using MSTSCLib;
public class Rdp : AxHost { public Rdp() : base("8B918B82-7985-4C24-89DF-C33AD2BBFBCD") { } }
public class AgentScreen : Form {
  [DllImport("user32.dll")] static extern bool SetProcessDPIAware();
  [DllImport("user32.dll")] static extern bool ShowWindow(IntPtr window, int how);
  [DllImport("user32.dll")] static extern bool SetWindowPos(IntPtr window, IntPtr after, int x, int y, int width, int height, uint flags);
  const int W = 1280, H = 720, BAR = 118;
  readonly string dir, helper; readonly int brain; readonly Dictionary<string, object> texts;
  bool auto, connected, set, large; int tries; Rectangle? home;  // home: where it was, while it is out of sight
  readonly Rdp rdp = new Rdp(); readonly Label words = new Label(); readonly Button again = new Button(); readonly Timer timer = new Timer();
  AgentScreen(string dir, int brain, string helper, Dictionary<string, object> texts) {
    this.dir = dir; this.brain = brain; this.helper = helper; this.texts = texts; auto = helper == "";
    Text = T("title", "MiniSkydive - AI's screen"); Font = new Font(SystemFonts.MessageBoxFont.FontFamily, 10); StartPosition = FormStartPosition.CenterScreen;
    ClientSize = new Size(W, H + BAR); MinimumSize = new Size(480, 360);
    Size bar = new Size(ClientSize.Width, BAR);
    words.SetBounds(14, 8, bar.Width - 200, BAR - 14); words.Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right; words.AutoEllipsis = true; words.UseMnemonic = false;
    again.SetBounds(bar.Width - 170, 30, 156, 44); again.Anchor = AnchorStyles.Top | AnchorStyles.Right; again.Text = T("retry", "Try again"); again.Visible = false; again.Click += delegate { Connect(); };
    ((System.ComponentModel.ISupportInitialize)rdp).BeginInit();
    rdp.SetBounds(0, BAR, W, H); rdp.Anchor = AnchorStyles.Top | AnchorStyles.Bottom | AnchorStyles.Left | AnchorStyles.Right;
    Controls.Add(rdp); Controls.Add(words); Controls.Add(again);
    ((System.ComponentModel.ISupportInitialize)rdp).EndInit();
    timer.Interval = 300; timer.Tick += delegate { Tick(); };
    Shown += delegate { if (!auto) { TopMost = true; Activate(); TopMost = false; Approve(); } timer.Start(); };
    FormClosing += delegate(object s, FormClosingEventArgs e) {
      if (connected && e.CloseReason == CloseReason.UserClosing && MessageBox.Show(this, T("confirm_close", "Turn the AI's screen off? Every program inside is closed, and what was not saved is lost."), Text, MessageBoxButtons.YesNo, MessageBoxIcon.Warning) != DialogResult.Yes) e.Cancel = true; };
    FormClosed += delegate { Quit("window closed", null); };
  }
  string T(string key, string english) { object v; return texts != null && texts.TryGetValue(key, out v) && v is string ? (string)v : english; }
  string P(string name) { return Path.Combine(dir, name); }
  void Log(string s) { try { File.AppendAllText(P("viewer.log"), DateTime.Now.ToString("HH:mm:ss ") + s + "\r\n", Encoding.UTF8); } catch (IOException) { } }
  void Say(string s) { if (words.Text != s) words.Text = s; }
  // While its window is minimized, the remote screen gives no pictures and takes no input. So that window is not left minimized: it
  // lies out of sight, without the focus, until the user calls it up from the taskbar.
  void OutOfSight() {
    if (!connected || WindowState != FormWindowState.Minimized) return;
    if (home == null) home = RestoreBounds;
    ShowWindow(Handle, 4);  // SW_SHOWNOACTIVATE
    large = WindowState == FormWindowState.Maximized;
    SetWindowPos(Handle, (IntPtr)1, -32000, -32000, 0, 0, 0x11);  // behind all others, same size, without the focus
  }
  protected override void OnResize(EventArgs e) { base.OnResize(e); if (connected) BeginInvoke((MethodInvoker)OutOfSight); }
  protected override void OnActivated(EventArgs e) {
    base.OnActivated(e); if (home == null) return;
    Rectangle back = home.Value; home = null;
    if (large) WindowState = FormWindowState.Normal;
    Bounds = back; if (large) WindowState = FormWindowState.Maximized;
  }
  // What it is opened for
  string Work() {
    try { return "\r\n" + File.ReadAllText(P("status.txt"), Encoding.UTF8); } catch (IOException) { return ""; }
  }
  void Quit(string why, string tell) {
    Log("exit: " + why); if (tell != null) File.WriteAllText(P("error.txt"), tell, new UTF8Encoding(false));
    Environment.Exit(0);  // without disposing of the control, which hangs
  }
  void Approve() {
    Say(T("approve", "Approve the administrator prompt. It may be flashing in the taskbar.") + Work());
    try {
      Process.Start(new ProcessStartInfo("powershell.exe", helper + " -ViewerPid " + Process.GetCurrentProcess().Id) { Verb = "runas", UseShellExecute = true, WindowStyle = ProcessWindowStyle.Hidden });
      Say(T("preparing", "Getting the screen ready..."));
    } catch (System.ComponentModel.Win32Exception e) { Quit("not approved: " + e.Message, T("not_approved", "Administrator approval is needed to turn on the AI's screen.")); }
  }
  void Connect() {
    again.Visible = false;
    try {
      var c = (IMsRdpClient9)rdp.GetOcx();
      if (!set) {
        set = true; var ev = (IMsTscAxEvents_Event)c; var prompt = (IMsRdpClientNonScriptable5)c;
        ev.OnConnecting += delegate { if (++tries > 4) Quit("3 wrong passwords", T("too_many", "The password was wrong 3 times. MiniSkydive stopped there, because Windows locks the account after more.")); };
        ev.OnLoginComplete += delegate { connected = true; tries = 0; Log("signed in"); File.WriteAllText(P("login.flag"), ""); };
        ev.OnDisconnected += delegate(int reason) {
          string why = ""; try { why = c.GetErrorDescription((uint)reason, (uint)c.ExtendedDisconnectReason); } catch (COMException) { }
          Log("disconnected " + reason + " " + why.Replace("\r\n", " ")); connected = false;
          if (auto) Quit("check finished", null);
          Say(T("disconnected", "Not connected.") + " " + why); again.Visible = true; };
        c.Server = "localhost"; c.UserName = Environment.UserName; c.Domain = Environment.UserDomainName;
        using (var k = Microsoft.Win32.Registry.CurrentUser.OpenSubKey(@"Software\Microsoft\IdentityCRL\UserExtendedProperties"))
          if (k != null && k.SubKeyCount > 0) { c.UserName = k.GetSubKeyNames()[0]; c.Domain = "MicrosoftAccount"; }
        c.DesktopWidth = W; c.DesktopHeight = H; c.ColorDepth = 32;
        c.AdvancedSettings9.SmartSizing = true; c.AdvancedSettings9.EnableCredSspSupport = true;
        c.AdvancedSettings9.RedirectClipboard = false; c.AdvancedSettings9.RedirectDrives = false; c.AdvancedSettings9.RedirectPrinters = false;
        c.SecuredSettings3.AudioRedirectionMode = 0;  // sound goes to this window, or the programs inside find no speaker at all and stay deaf
        prompt.AllowPromptingForCredentials = true; prompt.AllowCredentialSaving = false;
        object yes = true; ((IMsRdpExtendedSettings)c).set_Property("ConnectToChildSession", ref yes);
      }
      Say(T("sign_in", "Enter the password of your Windows account, not the PIN.") + Work()); c.Connect();
    } catch (Exception e) { Log("connect: " + e.Message); if (auto) Quit("connect failed", null); Say(e.Message); again.Visible = true; }
  }
  void Tick() {
    if (File.Exists(P("stop.flag"))) Quit("asked to", null);
    OutOfSight();  // if it was minimized before the screen was on
    try { Process.GetProcessById(brain); } catch (ArgumentException) { Quit("MiniSkydive has ended", null); }
    try {
      if (File.Exists(P("failed.txt"))) Quit("helper failed", T("failed", "The AI's screen could not be turned on.") + " " + File.ReadAllText(P("failed.txt"), Encoding.UTF8).Trim());
      if (!set && (auto || File.Exists(P("enabled.flag")))) Connect();
      if (connected) Say(File.Exists(P("status.txt")) ? File.ReadAllText(P("status.txt"), Encoding.UTF8) : T("ready", "Ready. You can cover or minimize this window. Tell MiniSkydive what to do."));
    } catch (IOException) { }  // being written just now
  }
  public static void Open(string dir, int brain, string helper, string texts) {
    SetProcessDPIAware(); Application.EnableVisualStyles();
    Application.Run(new AgentScreen(dir, brain, helper, (Dictionary<string, object>)new System.Web.Script.Serialization.JavaScriptSerializer().DeserializeObject(texts)));
  }
}
'@

function Show-Screen {
  Add-Type -TypeDefinition @'
using System; using System.Reflection; using System.Reflection.Emit; using System.Runtime.InteropServices;
public class Interop : ITypeLibImporterNotifySink {
  [DllImport("oleaut32.dll", CharSet=CharSet.Unicode, PreserveSig=false)] static extern void LoadTypeLibEx(string file, int kind, [MarshalAs(UnmanagedType.Interface)] out object lib);
  public void ReportEvent(ImporterEventKind kind, int code, string text) { } public Assembly ResolveRef(object lib) { return null; }
  public static void Write(string name) {
    object lib; LoadTypeLibEx(Environment.SystemDirectory + "\\mstscax.dll", 2, out lib);
    new TypeLibConverter().ConvertTypeLibToAssembly(lib, name, 0, new Interop(), null, null, "MSTSCLib", null).Save(name); }
}
'@
  [Environment]::CurrentDirectory = $Dir
  [Interop]::Write('MSTSCLib.dll')  # Windows' own remote desktop control, described for .NET
  $interop = "$Dir\MSTSCLib.dll"
  $script:loaded = [Reflection.Assembly]::LoadFrom($interop)
  [AppDomain]::CurrentDomain.add_AssemblyResolve({ param($s, $e) if ($e.Name -like 'MSTSCLib*') { $script:loaded } })
  Add-Type -TypeDefinition $ViewerCode -ReferencedAssemblies System.Windows.Forms, System.Drawing, System.Web.Extensions, $interop
  $me = [Security.Principal.WindowsIdentity]::GetCurrent()
  $arguments = if ($NoApproval) { '' } else {
    "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$PSCommandPath`" -Helper -Dir `"$Dir`" -Python `"$Python`" -Url `"$Url`" " +
    "-User `"$($me.Name)`" -Sid $($me.User.Value) -StartupFolder `"$([Environment]::GetFolderPath('Startup'))`"" }
  [AgentScreen]::Open($Dir, $BrainPid, $arguments, [IO.File]::ReadAllText("$Dir\texts.json"))
}

if ($MyInvocation.InvocationName -eq '.') { return }  # loaded by a test
try { if ($Helper) { Start-Helper } else { Show-Screen } }
catch { Write-Log "ERROR $($_.Exception.Message) $($_.ScriptStackTrace)"; Set-Content -LiteralPath "$Dir\error.txt" -Value $_.Exception.Message -Encoding UTF8; exit 1 }
