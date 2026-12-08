
param([string]$Archive=(Join-Path $env:TEMP 'alpacas-complete.zip'))
Add-Type -AssemblyName System.IO.Compression.FileSystem
Add-Type -TypeDefinition @"
using System;
using System.Collections.Generic;
using System.Linq;
using System.IO;
using System.IO.Compression;
public static class Alpacas {
 public static void Run(string path) {
 using(var output = new StreamWriter(Path.Combine(Path.GetTempPath(),"dynatrust-alpacas-cluster.csv")))
 using(var zip=ZipFile.OpenRead(path))
 foreach(var year in new[]{"1819","1920","2021"}) {
 var courses=new Dictionary<string, Dictionary<string, SortedDictionary<int,int>>>();
 using(var reader=new StreamReader(zip.GetEntry("dataset/"+year+"_log_activity.csv").Open())) {
 if(reader.ReadLine()!="ACTION_ID,COURSE_ID,USER_ID,CONTENT_ID,SESSION_ID,TIMESTAMP") throw new Exception("Unexpected schema");
 string line;
 while((line=reader.ReadLine())!=null) {
 var c=line.Split(',');
 if(c.Length!=6) throw new Exception("Unexpected CSV record");
 DateTime dt;
 if(!DateTime.TryParseExact(c[5].Substring(0,10),"yyyy-MM-dd",System.Globalization.CultureInfo.InvariantCulture,System.Globalization.DateTimeStyles.None,out dt)) throw new Exception("Unexpected date");
 int day=(int)(dt-new DateTime(2018,1,1)).TotalDays;
 if(!courses.ContainsKey(c[1])) courses[c[1]]=new Dictionary<string,SortedDictionary<int,int>>();
 var users=courses[c[1]];
 if(!users.ContainsKey(c[2])) users[c[2]]=new SortedDictionary<int,int>();
 var days=users[c[2]];
 int n; days.TryGetValue(day,out n); days[day]=n+1;
 }}
 foreach(var course in courses) {
 int start=course.Value.Values.Min(d=>d.Keys.First());
 int end=course.Value.Values.Max(d=>d.Keys.Last());
 Console.Error.WriteLine(year+" "+course.Key+" "+new DateTime(2018,1,1).AddDays(start).ToString("yyyy-MM-dd")+" "+new DateTime(2018,1,1).AddDays(end).ToString("yyyy-MM-dd")+" "+course.Value.Count);
 for(int week=4;week<=9;week++) {
 int cutoff=start+week*7-1;
 if(cutoff+7>end) continue;
 foreach(var student in course.Value) { var days=student.Value;
 if(days.Keys.First()>cutoff) continue;
 var prev=days.Keys.Where(d=>d<=cutoff).ToArray();
 int r=cutoff-prev.Last(), a=prev.Count(d=>d>cutoff-7);
 int hits=prev.Where(d=>d>cutoff-7).Sum(d=>days[d]);
 int b=prev.Count(d=>d>cutoff-28);
 int y=days.Keys.Any(d=>d>cutoff&&d<=cutoff+7)?0:1;
 output.WriteLine(string.Join(",",new[]{year,course.Key,week.ToString(),r.ToString(),a.ToString(),hits.ToString(),b.ToString(),y.ToString(),student.Key}));
 }}}
 }}
}
"@
[Alpacas]::Run($Archive)


