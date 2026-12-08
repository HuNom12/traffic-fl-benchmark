$WorkDir = ""
$rawArgs = New-Object System.Collections.Generic.List[string]

for ($i = 0; $i -lt $args.Count; $i++) {
    $arg = [string]$args[$i]
    if ($arg -eq "-WorkDir" -and ($i + 1) -lt $args.Count) {
        $WorkDir = [string]$args[$i + 1]
        $i++
    } elseif ($arg -like "-WorkDir=*") {
        $WorkDir = $arg.Substring(9)
    } else {
        $rawArgs.Add($arg)
    }
}

if ([string]::IsNullOrWhiteSpace($WorkDir)) {
    $WorkDir = (Get-Location).Path
}

# Refresh PATH from Machine + User environment so Strawberry Perl and MiKTeX are always available
$machinePath = [System.Environment]::GetEnvironmentVariable("Path", "Machine")
$userPath = [System.Environment]::GetEnvironmentVariable("Path", "User")
$combinedParts = @()
foreach ($segment in (($machinePath + ";" + $userPath + ";" + $env:Path) -split ";")) {
    if ($segment -and ($combinedParts -notcontains $segment)) {
        $combinedParts += $segment
    }
}
$env:Path = $combinedParts -join ";"

$resolvedWorkDir = (Resolve-Path -LiteralPath $WorkDir).Path.TrimEnd("\", "/")
$resolvedForward = $resolvedWorkDir.Replace("\", "/")

# Pick an unused drive letter for subst to bypass CP1252 Unicode path issues in Windows Perl
$drive = $null
foreach ($letter in @("Z", "Y", "X", "W", "V", "U", "T", "S", "R")) {
    if (-not (Test-Path "$($letter):\")) {
        $drive = "${letter}:"
        break
    }
}
if (-not $drive) {
    Write-Error "No unused drive letter available in Z..R for subst mapping."
    exit 1
}

# Normalize any path argument containing WorkDir so no non-ASCII path string reaches latexmk.pl
$cleanArgs = @()
foreach ($a in $rawArgs) {
    $norm = $a.Replace("\", "/")
    if ($norm.Equals($resolvedForward, [System.StringComparison]::OrdinalIgnoreCase)) {
        $cleanArgs += "."
    } elseif ($norm.StartsWith($resolvedForward + "/", [System.StringComparison]::OrdinalIgnoreCase)) {
        $rel = $norm.Substring($resolvedForward.Length + 1)
        $cleanArgs += $rel
    } else {
        $cleanArgs += $a
    }
}

subst $drive $resolvedWorkDir
if ($LASTEXITCODE -ne 0) {
    Write-Error "Failed to map $drive to $resolvedWorkDir via subst."
    exit $LASTEXITCODE
}

$exitCode = 1
try {
    Push-Location "$drive\"
    & latexmk @cleanArgs
    $exitCode = $LASTEXITCODE
} finally {
    Pop-Location
    subst $drive /D | Out-Null
}

exit $exitCode
