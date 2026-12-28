param(
    [string]$JavaHome = $env:JAVA_HOME,
    [string]$SdkRoot = $env:ANDROID_HOME,
    [switch]$Validar
)

$ErrorActionPreference = 'Stop'
if (-not $SdkRoot) {
    $SdkRoot = $env:ANDROID_SDK_ROOT
}
if (-not $JavaHome -or -not (Test-Path -LiteralPath (Join-Path $JavaHome 'bin\java.exe'))) {
    throw 'Indica un JDK 17 con -JavaHome o JAVA_HOME.'
}
if (-not $SdkRoot -or -not (Test-Path -LiteralPath (Join-Path $SdkRoot 'platforms\android-35\android.jar'))) {
    throw 'Indica un SDK con Android 35 instalado mediante -SdkRoot o ANDROID_HOME.'
}

$previousJava = $env:JAVA_HOME
$previousAndroid = $env:ANDROID_HOME
$previousSdk = $env:ANDROID_SDK_ROOT
Push-Location $PSScriptRoot
try {
    $env:JAVA_HOME = $JavaHome
    $env:ANDROID_HOME = $SdkRoot
    $env:ANDROID_SDK_ROOT = $SdkRoot
    $tasks = @(':app:assembleDebug')
    if ($Validar) {
        $tasks += @(':app:testDebugUnitTest', ':app:lintDebug')
    }
    & (Join-Path $PSScriptRoot 'gradlew.bat') --no-daemon --console=plain @tasks
    if ($LASTEXITCODE -ne 0) {
        throw "La compilacion o validacion fallo (codigo $LASTEXITCODE)."
    }
}
finally {
    Pop-Location
    $env:JAVA_HOME = $previousJava
    $env:ANDROID_HOME = $previousAndroid
    $env:ANDROID_SDK_ROOT = $previousSdk
}
