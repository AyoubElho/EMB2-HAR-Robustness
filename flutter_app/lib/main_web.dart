import "dart:convert";
// ignore: deprecated_member_use
import "package:flutter/material.dart";
import "package:http/http.dart" as http;

void main() => runApp(const HarApp());
const names = <String, String>{"WALKING":"Marche", "WALKING_UPSTAIRS":"Montée d’escaliers", "WALKING_DOWNSTAIRS":"Descente d’escaliers", "SITTING":"Assis", "STANDING":"Debout", "LAYING":"Allongé"};
const ink = Color(0xff142e42), teal = Color(0xff127782);

class HarApp extends StatelessWidget {
  const HarApp({super.key});
  @override
  Widget build(BuildContext context) => MaterialApp(
    debugShowCheckedModeBanner: false,
    title: "EMB-2 · Démonstration HAR",
    theme: ThemeData(useMaterial3: true, colorScheme: ColorScheme.fromSeed(seedColor: teal), scaffoldBackgroundColor: const Color(0xfff3f7f8), fontFamily: "Roboto"),
    home: const PreviewScreen(),
  );
}
class PreviewScreen extends StatefulWidget {
  const PreviewScreen({super.key});
  @override
  State<PreviewScreen> createState() => _PreviewScreenState();
}
class _PreviewScreenState extends State<PreviewScreen> {
  String activity = "WALKING", error = "";
  int angle = 0, index = 0;
  bool busy = false;
  Map<String, dynamic>? result;
  int requestVersion = 0;
  @override
  void initState() { super.initState(); load(); }
  Future<void> load() async {
    final version = ++requestVersion;
    setState(() { busy = true; error = ""; });
    try {
      final uri = Uri.base.resolve("/api/sample").replace(queryParameters: {"activity":activity, "angle":"$angle", "index":"$index"});
      final response = await http.get(uri);
      if (response.statusCode != 200) throw Exception("Erreur serveur ${response.statusCode}");
      final data = jsonDecode(response.body) as Map<String, dynamic>;
      if (mounted && version == requestVersion) setState(() { result = data; busy = false; });
    } catch (e) {
      if (mounted && version == requestVersion) setState(() { error = "Impossible de contacter le modèle local. Vérifiez que le serveur est lancé."; busy = false; });
    }
  }
  @override
  Widget build(BuildContext context) {
    final scores = (result?["scores"] as Map<String, dynamic>?) ?? {};
    final prediction = result?["prediction"] as String?;
    return Scaffold(body: SafeArea(child: Center(child: ConstrainedBox(constraints: const BoxConstraints(maxWidth: 1160), child: ListView(padding: const EdgeInsets.fromLTRB(24, 26, 24, 40), children: [
      Row(children: [Container(width: 42,height: 42,decoration: BoxDecoration(color: ink,borderRadius: BorderRadius.circular(12)),child: const Icon(Icons.sensors,color: Colors.white)), const SizedBox(width: 12), const Expanded(child: Column(crossAxisAlignment: CrossAxisAlignment.start,children:[Text("EMB-2",style: TextStyle(fontWeight: FontWeight.w800,fontSize: 16,color:ink,letterSpacing: 1)),Text("HUMAN ACTIVITY RECOGNITION",style:TextStyle(fontSize:10,letterSpacing:1,color:Color(0xff718793)))])), Container(padding: const EdgeInsets.symmetric(horizontal:12,vertical:7),decoration:BoxDecoration(color:const Color(0xffe0f2ee),borderRadius:BorderRadius.circular(20)),child:const Text("APERÇU LOCAL",style:TextStyle(fontSize:11,fontWeight:FontWeight.w700,color:teal)))]),
      const SizedBox(height: 38),
      const Text("Reconnaissance d’activité",style:TextStyle(fontSize:34,fontWeight:FontWeight.w800,letterSpacing:-1,color:ink)),
      const SizedBox(height: 8),
      const Text("Explorez les prédictions du modèle sur des signaux inertiels réels.",style:TextStyle(fontSize:16,color:Color(0xff627b88))),
      const SizedBox(height: 22),
      Container(padding:const EdgeInsets.all(16),decoration:BoxDecoration(color:const Color(0xfffff5df),borderRadius:BorderRadius.circular(12)),child:const Row(crossAxisAlignment:CrossAxisAlignment.start,children:[Icon(Icons.info_outline_rounded,color:Color(0xff996524),size:20),SizedBox(width:10),Expanded(child:Text("Aperçu navigateur : fenêtres UCI-HAR du sujet 1 et modèle INT8 exécuté localement. Aucun capteur du téléphone n’est utilisé ici. La rotation est simulée.",style:TextStyle(color:Color(0xff725124),height:1.4)))])),
      const SizedBox(height:24),
      LayoutBuilder(builder:(context, constraints) {
        final panels = [
          panel(Column(crossAxisAlignment:CrossAxisAlignment.start,children:[
            const Text("CONFIGURATION",style:TextStyle(color:teal,fontWeight:FontWeight.w800,letterSpacing:1.3,fontSize:11)),const SizedBox(height:10),const Text("Choisir un échantillon",style:TextStyle(color:ink,fontWeight:FontWeight.w700,fontSize:20)),const SizedBox(height:20),
            DropdownButtonFormField<String>(initialValue:activity,decoration:const InputDecoration(labelText:"Activité de référence",border:OutlineInputBorder()),items:names.entries.map((e)=>DropdownMenuItem(value:e.key,child:Text(e.value))).toList(),onChanged:(v){if(v!=null){setState((){activity=v;index=0;});load();}}),const SizedBox(height:16),
            DropdownButtonFormField<int>(initialValue:angle,decoration:const InputDecoration(labelText:"Rotation simulée autour de Z",border:OutlineInputBorder()),items:[0,15,30,45,90,180].map((v)=>DropdownMenuItem(value:v,child:Text("$v°"))).toList(),onChanged:(v){if(v!=null){setState(()=>angle=v);load();}}),const SizedBox(height:20),
            SizedBox(width:double.infinity,child:FilledButton.icon(onPressed:busy?null:(){setState(()=>index++);load();},icon:const Icon(Icons.skip_next_rounded),label:const Text("Échantillon suivant"),style:FilledButton.styleFrom(backgroundColor:teal,padding:const EdgeInsets.symmetric(vertical:18)))),const SizedBox(height:16),
            Text(result==null?"Chargement…":"Sujet ${result!["subject"]}  ·  Fenêtre ${result!["sample_number"]} / ${result!["sample_count"]}",style:const TextStyle(color:Color(0xff758995),fontSize:12)),
          ])),
          panel(Column(crossAxisAlignment:CrossAxisAlignment.start,children:[
            const Text("RÉSULTAT DU MODÈLE",style:TextStyle(color:teal,fontWeight:FontWeight.w800,letterSpacing:1.3,fontSize:11)),const SizedBox(height:10),
            Row(children:[Expanded(child:Text(prediction==null?"En attente…":names[prediction]!,style:const TextStyle(color:ink,fontWeight:FontWeight.w800,fontSize:26))),if(busy) const SizedBox(width:20,height:20,child:CircularProgressIndicator(strokeWidth:2)) else if(prediction!=null) Icon(prediction==result!["reference"]?Icons.check_circle:Icons.warning_amber_rounded,color:prediction==result!["reference"]?teal:Colors.orange)]),
            const SizedBox(height:8),Text(result==null?"":"Référence : ${names[result!["reference"]]}  ·  inférence locale : ${(result!["latency_ms"] as num).toStringAsFixed(2)} ms",style:const TextStyle(color:Color(0xff758995),fontSize:12)),const SizedBox(height:24),
            ...names.entries.map((e){final value=(scores[e.key] as num?)?.toDouble()??0;return Padding(padding:const EdgeInsets.only(bottom:10),child:Column(children:[Row(children:[Expanded(child:Text(e.value,style:const TextStyle(fontSize:12,color:ink))),Text("${(value*100).toStringAsFixed(1)} %",style:const TextStyle(fontSize:12,fontWeight:FontWeight.w700,color:ink))]),const SizedBox(height:5),ClipRRect(borderRadius:BorderRadius.circular(4),child:LinearProgressIndicator(value:value.clamp(0.0,1.0),minHeight:6,backgroundColor:const Color(0xffeaf0f1),color:e.key==prediction?teal:const Color(0xffabc7cb)))]));}),
          ])),
        ];
        if(constraints.maxWidth < 700) return Column(children:[panels[0],const SizedBox(height:16),panels[1]]);
        return Row(crossAxisAlignment:CrossAxisAlignment.start,children:[Expanded(flex:4,child:panels[0]),const SizedBox(width:16),Expanded(flex:5,child:panels[1])]);
      }),
      if(error.isNotEmpty) Padding(padding:const EdgeInsets.only(top:16),child:Text(error,style:const TextStyle(color:Colors.red))),
      const SizedBox(height:16),
      panel(Column(crossAxisAlignment:CrossAxisAlignment.start,children:[const Text("SIGNAL ACCÉLÉROMÈTRE",style:TextStyle(color:teal,fontWeight:FontWeight.w800,letterSpacing:1.3,fontSize:11)),const SizedBox(height:10),const Text("Trois axes · 2,56 secondes",style:TextStyle(color:ink,fontWeight:FontWeight.w700,fontSize:19)),const SizedBox(height:6),const Text("Échantillons de la fenêtre sélectionnée, en g",style:TextStyle(color:Color(0xff758995),fontSize:12)),const SizedBox(height:12),SizedBox(height:160,width:double.infinity,child:CustomPaint(painter:SignalPainter(result?["accelerometer"] as List<dynamic>?))),const SizedBox(height:8),const Row(children:[Legend("X",Color(0xff127782)),SizedBox(width:18),Legend("Y",Color(0xffeea85c)),SizedBox(width:18),Legend("Z",Color(0xff7594cf))])])),
      const SizedBox(height:20),const Text("Projet de recherche · Modèle pilote, résultats non validés sur appareil.",style:TextStyle(color:Color(0xff8b9da6),fontSize:12)),
    ])))));
  }
  Widget panel(Widget child)=>Container(width:double.infinity,padding:const EdgeInsets.all(22),decoration:BoxDecoration(color:Colors.white,borderRadius:BorderRadius.circular(16),border:Border.all(color:const Color(0xffe2ebed))),child:child);
}
class Legend extends StatelessWidget {
  const Legend(this.label,this.color,{super.key}); final String label; final Color color;
  @override Widget build(BuildContext context)=>Row(children:[Container(width:10,height:10,decoration:BoxDecoration(color:color,shape:BoxShape.circle)),const SizedBox(width:5),Text(label,style:const TextStyle(color:Color(0xff758995),fontSize:11))]);
}
class SignalPainter extends CustomPainter {
  SignalPainter(this.points); final List<dynamic>? points;
  @override void paint(Canvas canvas, Size size) {
    final grid=Paint()..color=const Color(0xffe9f0f2)..strokeWidth=1;
    for(var i=0;i<5;i++){final y=size.height*i/4; canvas.drawLine(Offset(0,y),Offset(size.width,y),grid);}
    if(points==null || points!.length<2) return;
    final vals=points!.expand((row)=>(row as List).map((v)=>(v as num).toDouble())).toList();
    final min=vals.reduce((a,b)=>a<b?a:b), max=vals.reduce((a,b)=>a>b?a:b), range=(max-min).abs()<.001?1.0:max-min;
    final colors=[teal,const Color(0xffeea85c),const Color(0xff7594cf)];
    for(var axis=0;axis<3;axis++){final path=Path();for(var i=0;i<points!.length;i++){final v=(points![i][axis] as num).toDouble();final x=size.width*i/(points!.length-1),y=size.height-((v-min)/range)*size.height;if(i==0){path.moveTo(x,y);}else{path.lineTo(x,y);}}canvas.drawPath(path,Paint()..color=colors[axis]..style=PaintingStyle.stroke..strokeWidth=1.8);}
  }
  @override bool shouldRepaint(covariant SignalPainter oldDelegate)=>oldDelegate.points!=points;
}
