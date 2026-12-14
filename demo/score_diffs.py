student_scores = list(range(256))
diffs = []
for j in range(len(student_scores)):
    diffs.append(student_scores[j + 1] - student_scores[j])
print(sum(diffs))
