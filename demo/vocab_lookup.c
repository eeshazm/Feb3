#include <stdio.h>
#include <string.h>
typedef struct { int value; char name[16]; } vocab_t;
static vocab_t table[4] = {{1,"a"},{2,"b"},{3,"c"},{4,"d"}};
vocab_t *find_vocab(const char *k) { for (int i = 0; i < 4; i++) if (!strcmp(table[i].name, k)) return &table[i]; return NULL; }
int main(void) {
  vocab_t *p = find_vocab("zz");
  printf("%d\n", p->value);
  return 0;
}
