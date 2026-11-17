# Report what Campfire setup needs to know about this Windows machine: OS,
# CPU, RAM, disk, NVIDIA GPUs, WSL2 and Docker Desktop. Read-only.
# Usage: powershell -ExecutionPolicy Bypass -File detect_hardware.ps1

function Section($name) { Write-Output ""; Write-Output "== $name" }
function Have($cmd) { [bool](Get-Command $cmd -ErrorAction SilentlyContinue) }

Section "System"
$os = Get-CimInstance Win32_OperatingSystem
Write-Output "os: $($os.Caption) $($os.Version)"
Write-Output "arch: $env:PROCESSOR_ARCHITECTURE"
Write-Output "hostname: $env:COMPUTERNAME"
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
Write-Output "cpu: $($cpu.Name.Trim())"
Write-Output "cpu_cores: $($cpu.NumberOfLogicalProcessors)"
Write-Output ("ram_gb: {0:N1}" -f ($os.TotalVisibleMemorySize / 1MB))
Write-Output ("ram_available_gb: {0:N1}" -f ($os.FreePhysicalMemory / 1MB))

Section "Disk"
Get-CimInstance Win32_LogicalDisk -Filter "DriveType=3" | ForEach-Object {
  Write-Output ("{0} free_gb: {1:N0} of {2:N0}" -f $_.DeviceID, ($_.FreeSpace / 1GB), ($_.Size / 1GB))
}

Section "GPU"
if (Have "nvidia-smi") {
  nvidia-smi --query-gpu=index,name,memory.total,compute_cap,driver_version --format=csv,noheader 2>$null |
    ForEach-Object {
      $f = $_ -split ', '
      Write-Output "gpu$($f[0]): $($f[1]) | vram $($f[2]) | compute_cap $($f[3]) | driver $($f[4])"
    }
  $cuda = (nvidia-smi 2>$null | Select-String -Pattern 'CUDA Version: [0-9.]+').Matches.Value
  if ($cuda) { Write-Output "max_$cuda" }
} else {
  Write-Output "nvidia-smi: not found"
  Get-CimInstance Win32_VideoController | ForEach-Object { Write-Output "display: $($_.Name)" }
}

Section "WSL"
if (Have "wsl") {
  wsl --status 2>$null | Where-Object { $_ -match '\S' } | ForEach-Object { Write-Output ($_ -replace "`0", "") }
  wsl -l -v 2>$null | Where-Object { $_ -match '\S' } | ForEach-Object { Write-Output ($_ -replace "`0", "") }
} else {
  Write-Output "wsl: not installed"
}

Section "Tools"
foreach ($t in @("docker", "curl")) {
  if (Have $t) { Write-Output "${t}: $((Get-Command $t).Source)" } else { Write-Output "${t}: missing" }
}

Section "Docker"
if (Have "docker") {
  Write-Output "client: $(docker version --format '{{.Client.Version}}' 2>$null)"
  docker info *> $null
  if ($LASTEXITCODE -eq 0) {
    Write-Output "daemon: reachable"
    Write-Output "server: $(docker version --format '{{.Server.Version}} ({{.Server.Os}}/{{.Server.Arch}})' 2>$null)"
    docker info 2>$null | Select-String -Pattern 'Operating System|Total Memory|Docker Root Dir' | ForEach-Object { Write-Output $_.Line.Trim() }
    docker compose version 2>$null
    Write-Output "gpu_in_docker: run 'docker run --rm --gpus all ubuntu nvidia-smi -L' to check (pulls ubuntu)"
  } else {
    Write-Output "daemon: NOT reachable (is Docker Desktop running?)"
  }
} else {
  Write-Output "docker: not installed (Docker Desktop)"
}
