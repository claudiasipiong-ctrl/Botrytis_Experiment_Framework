# Consolidación de evidencia

`tools/consolidate_tesis.py` inventaría respaldos y ejecuta el consolidado histórico. Para ejecutarlo en Windows desde la raíz del código, use PowerShell.

```powershell
.\scripts\Invoke-ConsolidadoTesis.ps1 -Mode Today -Downloads "$env:USERPROFILE\Downloads" -ProjectRoot (Get-Location).Path
```

La salida se guarda en `.botrytis-work/Consolidado_Tesis`. El modo `Tomorrow` corresponde a la reanudación. Los respaldos con datos, pesos y resultados originales se conservan fuera del repositorio.
