# DetectionCamera - Run in conda environment
$CondaPath = "C:/Users/Bady/anaconda3/Scripts/conda.exe"
$EnvPath = "c:\Users\Bady\Documents\Projekty\DetectionCamera\.conda"
$ScriptPath = "c:\Users\Bady\Documents\Projekty\DetectionCamera\main.py"

& $CondaPath run -p $EnvPath python $ScriptPath
