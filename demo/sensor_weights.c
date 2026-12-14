#include <stdio.h>
#include <stdlib.h>

typedef struct {
    int rows;
    int channels;
} Recording;

double *channel_weights(const Recording *rec) {
    int n = rec->channels;
    double *w = malloc(n * sizeof(double));
    for (int i = 0; i < rec->rows; i++) {
        w[i] = 1.0 / (i + 1);
    }
    return w;
}

int main(void) {
    Recording rec = {5000000, 4};
    double *w = channel_weights(&rec);
    double total = 0;
    for (int c = 0; c < rec.channels; c++) {
        total += w[c];
    }
    printf("weight sum: %.3f\n", total);
    free(w);
    return 0;
}