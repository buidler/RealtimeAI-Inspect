Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")

scriptDir = fso.GetParentFolderName(WScript.ScriptFullName)
projectDir = fso.GetParentFolderName(scriptDir)

pythonw1 = fso.BuildPath(projectDir, ".venv\Scripts\pythonw.exe")
pythonw2 = fso.BuildPath(fso.GetParentFolderName(projectDir), ".venv\Scripts\pythonw.exe")
python1 = fso.BuildPath(projectDir, ".venv\Scripts\python.exe")
python2 = fso.BuildPath(fso.GetParentFolderName(projectDir), ".venv\Scripts\python.exe")
guiPath = fso.BuildPath(scriptDir, "infer_gui.py")

If fso.FileExists(pythonw1) Then
    pythonExe = pythonw1
ElseIf fso.FileExists(pythonw2) Then
    pythonExe = pythonw2
ElseIf fso.FileExists(python1) Then
    pythonExe = python1
ElseIf fso.FileExists(python2) Then
    pythonExe = python2
Else
    pythonExe = "pythonw"
End If

cmd = """" & pythonExe & """ """ & guiPath & """"
shell.Run cmd, 0, False
