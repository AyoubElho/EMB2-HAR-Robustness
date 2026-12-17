import 'package:flutter_test/flutter_test.dart';
import 'package:emb2_har/main.dart';

void main() {
  testWidgets('affiche l interface H3.2 Release et la capture guidee', (tester) async {
    await tester.pumpWidget(const HarApp());
    expect(find.text('EMB-2 · Campagne H3.2 Release'), findsOneWidget);
    expect(find.textContaining('Phase A : Capture guidée 6 activités'), findsOneWidget);
  });
}
