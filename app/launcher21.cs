using System;
using System.Diagnostics;
using System.IO;
class Launcher {
 static int Main() {
   string root=AppDomain.CurrentDomain.BaseDirectory;
#if V21
   string mode="v21";
#elif V211
   string mode="v21.1";
#else
   string mode="view";
#endif
   try {
     var info=new ProcessStartInfo(Path.Combine(root,"runtime","python","python.exe"),"-B -s \""+Path.Combine(root,"app","external.py")+"\" "+mode);
     info.WorkingDirectory=root; info.UseShellExecute=false;
     info.EnvironmentVariables["PYTHONUTF8"]="1";
     info.EnvironmentVariables["PYTHONNOUSERSITE"]="1";
     info.EnvironmentVariables["PYTHONPATH"]="";
     info.EnvironmentVariables["HF_HUB_OFFLINE"]="1";
     info.EnvironmentVariables["TRANSFORMERS_OFFLINE"]="1";
     using(var p=Process.Start(info)){p.WaitForExit(); if(p.ExitCode==0)return 0; Console.WriteLine("Exit code: "+p.ExitCode);}
   } catch(Exception e){Console.WriteLine(e.Message);}
   Console.WriteLine("Press Enter to close."); Console.ReadLine(); return 1;
 }
}

