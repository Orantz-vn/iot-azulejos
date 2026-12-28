$tokenSeguro = Read-Host "Introduce el token de Telegram" -AsSecureString
$puntero = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($tokenSeguro)
try {
    $env:TELEGRAM_BOT_TOKEN = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($puntero)
}
finally {
    [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($puntero)
    Remove-Variable tokenSeguro, puntero
}