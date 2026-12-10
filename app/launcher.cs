using System;
using System.Diagnostics;
using System.IO;
class Launcher {
 static int Main() {
   string root=AppDomain.CurrentDomain.BaseDirectory;
#if V21
   string mode="v22-rag";
#elif V211
   string mode="v22-direct";
#else
   string mode="view";
#endif
   try {
     string python=null, prefix="";
     string[] commands={"py","py","python","python3"};
     string[] args={"-3.12 ","-3 ","",""};
     for(int i=0;i<commands.Length;i++){
       try{
         var check=new ProcessStartInfo(commands[i],args[i]+"-c \"import sys;sys.exit(0 if (3,11)<=sys.version_info[:2]<=(3,14) else 1)\"");
         check.UseShellExecute=false;check.CreateNoWindow=true;
         using(var p=Process.Start(check)){ if(p.WaitForExit(12000)&&p.ExitCode==0){python=commands[i];prefix=args[i];break;} }
       }catch{}
     }
     if(python==null){Console.WriteLine("Python 3.11-3.14 not found. Python must be on PATH."); Console.ReadLine();return 1;}
     var info=new ProcessStartInfo(python,prefix+"-B -s \""+Path.Combine(root,"app","bootstrap.py")+"\" "+mode);
     info.WorkingDirectory=root;info.UseShellExecute=false;
     info.EnvironmentVariables["PYTHONUTF8"]="1";info.EnvironmentVariables["PYTHONNOUSERSITE"]="1";info.EnvironmentVariables["PYTHONPATH"]="";
     info.EnvironmentVariables.Remove("HF_HUB_OFFLINE");info.EnvironmentVariables.Remove("TRANSFORMERS_OFFLINE");
     using(var p=Process.Start(info)){p.WaitForExit();if(p.ExitCode==0)return 0;Console.WriteLine("Exit code: "+p.ExitCode);}
   }catch(Exception e){Console.WriteLine(e.Message);}
   Console.WriteLine("Press Enter to close.");Console.ReadLine();return 1;
 }
}

