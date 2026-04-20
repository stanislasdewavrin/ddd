# tools/

Outils auxiliaires utilises par `launch.bat`.

## `ddd_nvidia_profile.nip`

Profil NVIDIA DRS (Driver Settings) qui force `ddd_python.exe` (une
copie renommee de `python.exe` de la venv) a utiliser la carte graphique
dediee NVIDIA plutot que l'iGPU integre, sur les laptops hybrides
Optimus. Importe automatiquement au premier lancement.

Le renommage `python.exe -> ddd_python.exe` sert a isoler le profil :
les autres installations Python de ta machine ne sont pas affectees.

## `nvidiaProfileInspector.exe`

**Non versionne** - telecharge automatiquement par `launch.bat` depuis
[github.com/Orbmu2k/nvidiaProfileInspector](https://github.com/Orbmu2k/nvidiaProfileInspector)
(MIT, gratuit, reverse-engineering non-officiel de NVAPI).

C'est l'outil qui applique le `.nip` ci-dessus a la base DRS de NVIDIA.
Pour le mettre a jour manuellement : supprime l'exe, il sera re-telecharge
au prochain lancement.
