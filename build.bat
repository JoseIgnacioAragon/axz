@echo off
REM SPDX-License-Identifier: Apache-2.0
REM Copyright (c) 2026 José Ignacio Aragón
REM
REM Windows build & test script (MSVC cl.exe + optional Odin).
REM Run from a Developer Command Prompt for Visual Studio (x64).

setlocal enabledelayedexpansion

if not exist build mkdir build

echo [build] Compiling libaxz.lib + axz.exe + test_axz.exe (MSVC x64)...
cl /nologo /std:c11 /O2 /W4 /utf-8 /D_CRT_SECURE_NO_WARNINGS /Ic\include /Ic\src ^
   /c c\src\axz_simd.c       /Fobuild\axz_simd.obj || exit /b 1
cl /nologo /std:c11 /O2 /W4 /utf-8 /D_CRT_SECURE_NO_WARNINGS /Ic\include /Ic\src ^
   /c c\src\axz_transforms.c /Fobuild\axz_transforms.obj || exit /b 1
cl /nologo /std:c11 /O2 /W4 /utf-8 /D_CRT_SECURE_NO_WARNINGS /Ic\include /Ic\src ^
   /c c\src\axz_codec.c      /Fobuild\axz_codec.obj || exit /b 1
cl /nologo /std:c11 /O2 /W4 /utf-8 /D_CRT_SECURE_NO_WARNINGS /Ic\include /Ic\src ^
   /c c\src\axz_archive.c    /Fobuild\axz_archive.obj || exit /b 1

lib /nologo /OUT:build\axz.lib ^
    build\axz_simd.obj build\axz_transforms.obj build\axz_codec.obj build\axz_archive.obj || exit /b 1

cl /nologo /std:c11 /O2 /W4 /utf-8 /D_CRT_SECURE_NO_WARNINGS /Ic\include ^
   c\cli\main.c build\axz.lib /Febuild\axz.exe || exit /b 1

cl /nologo /std:c11 /O2 /W4 /utf-8 /D_CRT_SECURE_NO_WARNINGS /Ic\include ^
   tests\test_axz.c build\axz.lib /Febuild\test_axz.exe || exit /b 1

cl /nologo /std:c11 /O2 /W4 /utf-8 /D_CRT_SECURE_NO_WARNINGS /Ic\include ^
   examples\basic.c build\axz.lib /Febuild\example_basic.exe || exit /b 1

echo [test] Running C test suite...
build\test_axz.exe || exit /b 1

echo [test] Running C example...
build\example_basic.exe || exit /b 1

where odin >nul 2>&1
if %ERRORLEVEL%==0 (
    echo [test] Running Odin test suite...
    odin test odin\axz -o:speed -out:build\test_axz_odin.exe || exit /b 1

    echo [test] Running C ^<^-^> Odin wire interop...
    odin build tests\interop_odin.odin -file -o:speed -out:build\interop_odin.exe || exit /b 1
    if not exist build\interop_tmp mkdir build\interop_tmp
    build\test_axz.exe --interop-dump build\interop_tmp || exit /b 1
    build\interop_odin.exe verify-c build\interop_tmp || exit /b 1
    build\interop_odin.exe dump-odin build\interop_tmp || exit /b 1
    build\test_axz.exe --interop-verify build\interop_tmp || exit /b 1
    rmdir /s /q build\interop_tmp
)

echo === ALL WINDOWS BUILDS AND TESTS PASSED ===
endlocal
