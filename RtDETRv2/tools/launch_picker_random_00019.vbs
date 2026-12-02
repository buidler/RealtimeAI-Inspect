Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")

scriptDir = fso.GetParentFolderName(WScript.ScriptFullName)
projectDir = fso.GetParentFolderName(scriptDir)

pythonw = "D:\download\anaconda\pythonw.exe"
python = "D:\download\anaconda\python.exe"
toolPath = fso.BuildPath(scriptDir, "interactive_dump_boundary_patches_v2.py")
configPath = fso.BuildPath(projectDir, "configs\rtdetrv2\rtdetrv2_fiber.yml")
resumePath = fso.BuildPath(projectDir, "output\rtdetrv2_fiber_4\best.pth")
samPath = fso.BuildPath(projectDir, "sam_hq_vit_h.pth")
imageDir = fso.BuildPath(projectDir, "temp\picker_random_00019\images")
saveDir = fso.BuildPath(projectDir, "temp\picker_random_00019\output")

If fso.FileExists(pythonw) Then
    pythonExe = pythonw
Else
    pythonExe = python
End If

cmd = """" & pythonExe & """ """ & toolPath & """ -c """ & configPath & _
    """ -r """ & resumePath & """ --image-dir """ & imageDir & """ --save-dir """ & saveDir & _
    """ --use-hq-sam --hq-sam-checkpoint """ & samPath & """ --hq-sam-model-type vit_h"

shell.Run cmd, 1, False
