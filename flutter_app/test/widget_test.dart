import 'package:flutter_test/flutter_test.dart';
import 'package:emb2_har/main.dart';

void main() {
  testWidgets('affiche le prototype et son avertissement', (tester) async {
    await tester.pumpWidget(const HarApp());
    expect(find.text('EMB-2 · Activité'), findsOneWidget);
    expect(find.textContaining('modèle pilote non validé'), findsOneWidget);
  });
}
