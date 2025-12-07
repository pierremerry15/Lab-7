#include <stdio.h>
#include <stdlib.h>
#include <pthread.h>
#include <time.h>

#define DIM 20          /* Matrix dimension: 20 x 20 */
#define THREAD_COUNT 10 /* Exactly 10 threads */

/* Global matrices so all threads can access them */
int A[DIM][DIM];
int B[DIM][DIM];

int Csum[DIM][DIM];    /* A + B */
int Cdiff[DIM][DIM];   /* A - B */
int Cprod[DIM][DIM];   /* A * B (matrix multiplication) */

/* Info each thread needs to know which rows to compute */
typedef struct {
    int tid;       /* thread index: 0 .. THREAD_COUNT-1 */
    int row_begin; /* inclusive start row */
    int row_end;   /* exclusive end row */
} WorkChunk;

/* Fill a DIM x DIM matrix with random values in [1, 10] */
static void init_matrix(int m[DIM][DIM]) {
    for (int i = 0; i < DIM; i++) {
        for (int j = 0; j < DIM; j++) {
            m[i][j] = rand() % 10 + 1;
        }
    }
}

/* Print a DIM x DIM matrix in a grid format */
static void show_matrix(int m[DIM][DIM]) {
    for (int i = 0; i < DIM; i++) {
        for (int j = 0; j < DIM; j++) {
            printf("%5d", m[i][j]);
        }
        printf("\n");
    }
    printf("\n");
}

/*
 * Thread function:
 *  - computes A + B, A - B, and A * B
 *  - only for rows in [row_begin, row_end).
 */
static void *matrix_worker(void *arg) {
    WorkChunk *chunk = (WorkChunk *)arg;
    int start = chunk->row_begin;
    int stop  = chunk->row_end;

    // printf("Thread %d: rows %d..%d\n", chunk->tid, start, stop - 1);

    for (int i = start; i < stop; i++) {
        for (int j = 0; j < DIM; j++) {
            int a_ij = A[i][j];
            int b_ij = B[i][j];

            /* Element‑wise sum and difference */
            Csum[i][j]  = a_ij + b_ij;
            Cdiff[i][j] = a_ij - b_ij;

            /* Standard matrix multiplication:
             * Cprod[i][j] = sum_k A[i][k] * B[k][j]
             */
            int dot = 0;
            for (int k = 0; k < DIM; k++) {
                dot += A[i][k] * B[k][j];
            }
            Cprod[i][j] = dot;
        }
    }

    return NULL; /* nothing to return to pthread_join */
}

int main(void) {
    /* Seed RNG once at program start (required) */
    srand((unsigned int)time(NULL));

    /* 1. Initialize input matrices with random values. */
    init_matrix(A);
    init_matrix(B);

    /* 2. Show the input matrices so we can verify the results. */
    printf("Matrix A:\n");
    show_matrix(A);

    printf("Matrix B:\n");
    show_matrix(B);

    /* 3. Set up threads and their work ranges. */
    pthread_t threads[THREAD_COUNT];
    WorkChunk tasks[THREAD_COUNT];

    /* For DIM = 20 and THREAD_COUNT = 10, this gives 2 rows per thread. */
    int rows_per_thread = DIM / THREAD_COUNT;

    for (int t = 0; t < THREAD_COUNT; t++) {
        tasks[t].tid        = t;
        tasks[t].row_begin  = t * rows_per_thread;

        /* Last thread takes any leftover rows (good habit for general N). */
        if (t == THREAD_COUNT - 1) {
            tasks[t].row_end = DIM;
        } else {
            tasks[t].row_end = tasks[t].row_begin + rows_per_thread;
        }

        int rc = pthread_create(&threads[t], NULL, matrix_worker, &tasks[t]);
        if (rc != 0) {
            fprintf(stderr, "Error: pthread_create failed for thread %d\n", t);
            exit(EXIT_FAILURE);
        }
    }

    /* 4. Wait for all threads to complete their assigned rows. */
    for (int t = 0; t < THREAD_COUNT; t++) {
        pthread_join(threads[t], NULL);
    }

    /* 5. Print the result matrices. */
    printf("Results:\n");

    printf("A + B (Sum):\n");
    show_matrix(Csum);

    printf("A - B (Difference):\n");
    show_matrix(Cdiff);

    printf("A * B (Product):\n");
    show_matrix(Cprod);

    return 0;
}
