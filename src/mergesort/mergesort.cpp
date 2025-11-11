//
// Created by Yang Yufan on 2023/10/31.
// Email: yufanyang1@link.cuhk.edu.cn
//
// Parallel Merge Sort
//

#include <iostream>
#include <vector>
#include "../utils.hpp"

constexpr int INSERTION_SORT_THRESHOLD = 32;

void insertionSort(std::vector<int>& vec, int low, int high) {
    for (int i = low+1; i <= high; ++i) {
        int key = vec[i], j = i - 1;
        while (j >= low && vec[j] > key) {
            vec[j + 1] = vec[j];
            j--;
        }
        vec[j + 1] = key;
    }
}

void merge(std::vector<int>& vec, int l, int m, int r) {
    int n1 = m - l + 1;
    int n2 = r - m;

    std::vector<int> L(n1), R(n2);
    for (int i = 0; i < n1; i++) L[i] = vec[l + i];
    for (int i = 0; i < n2; i++) R[i] = vec[m + 1 + i];

    int i = 0, j = 0, k = l;
    while (i < n1 && j < n2) {
        if (L[i] <= R[j])
            vec[k++] = L[i++];
        else
            vec[k++] = R[j++];
    }

    while (i < n1) vec[k++] = L[i++];
    while (j < n2) vec[k++] = R[j++];
    
}

void parMerge(std::vector<int>& vec, std::vector<int>& vec2,
              int l1, int r1, int l2, int r2, int l3, int depth) {
    int n1 = r1 - l1 + 1;
    int n2 = r2 - l2 + 1;

    if ((n1 + n2) < 1000 || depth > 3) {
        int i = l1, j = l2, k = l3;
        while (i <= r1 && j <= r2) {
            if (vec[i] <= vec[j])
                vec2[k++] = vec[i++];
            else
                vec2[k++] = vec[j++];
        }
        while (i <= r1) vec2[k++] = vec[i++];
        while (j <= r2) vec2[k++] = vec[j++];
        return;
    }

    int mid1 = (l1 + r1) / 2;
    int mid_val = vec[mid1];

    int low = l2, high = r2 + 1;
    while (low < high) {
        int mid = (low + high) / 2;
        if (vec[mid] < mid_val)
            low = mid + 1;
        else
            high = mid;
    }
    int mid2 = low;
    int mid3 = l3 + (mid1 - l1) + (mid2 - l2);
    vec2[mid3] = mid_val;

#pragma omp task shared(vec, vec2) if (depth < 3)
    parMerge(vec, vec2, l1, mid1 - 1, l2, mid2 - 1, l3, depth + 1);
#pragma omp task shared(vec, vec2) if (depth < 3)
    parMerge(vec, vec2, mid1 + 1, r1, mid2, r2, mid3 + 1, depth + 1);
#pragma omp taskwait
}

void parMergeSort(std::vector<int>& vec, const int &l, const int &r, int depth) {
    if (r - l < INSERTION_SORT_THRESHOLD) {
        insertionSort(vec, l, r);
        return;
    }
    int m = l + (r - l) / 2;
#pragma omp task shared(vec) if (depth < 4)
    parMergeSort(vec, l, m, depth + 1);
#pragma omp task shared(vec) if (depth < 4)
    parMergeSort(vec, m + 1, r, depth + 1);
#pragma omp taskwait
    std::vector<int> temp(r - l + 1);
    parMerge(vec, temp, l, m, m + 1, r, 0, depth);
    for (int i = 0; i < (r - l + 1); ++i)
        vec[l + i] = temp[i];
}

void mergeSort(std::vector<int>& vec, int l, int r, int thread_num) {
#pragma omp parallel num_threads(thread_num)
    {
#pragma omp single
        {
            parMergeSort(vec, l, r, 0);
        }
    }
}

int main(int argc, char** argv) {
    // Verify input argument format
    if (argc != 3) {
        throw std::invalid_argument(
            "Invalid argument, should be: ./executable threads_num vector_size\n"
            );
    }
    const int thread_num = atoi(argv[1]);
    const int size = atoi(argv[2]);
    std::vector<int> vec = createUniformVec(size); // use default seed
    std::vector<int> vec_clone = vec;

    std::vector<int> S(size);
    std::vector<int> L(size);
    std::vector<int> results(size);

    auto start_time = std::chrono::high_resolution_clock::now();

    mergeSort(vec, 0, size - 1, thread_num);

    auto end_time = std::chrono::high_resolution_clock::now();
    auto elapsed_time = std::chrono::duration_cast<std::chrono::milliseconds>(
        end_time - start_time);
    
    std::cout << "Merge Sort Complete!" << std::endl;
    std::cout << "Execution Time: " << elapsed_time.count() << " milliseconds"
              << std::endl;

    checkSortResult(vec_clone, vec);
}
