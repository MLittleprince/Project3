//
// Created by Mengkang Li on 2025/10/27.
//
// Modified by Liu Yuxuan on 2024/10/28
// Email: yuxuanliu1@link.cuhk.edu.cn
//
// Task #4: Parallel Binary Search for Data Array on CPU
//

#include <iostream>
#include <vector>
#include <omp.h>
#include <algorithm>
#include "../utils.hpp"

/**
 * TODO: Implement parallel binary search for multiple targets using OpenMP
 */

inline int binarySearchWithHint(const std::vector<int>& vec, int target, int hint) {
    int left = 0;
    int right = vec.size() - 1;
    int result = -1;
    
    if (hint >= 0 && hint < vec.size()) {
        if (vec[hint] <= target) {
            left = hint;
            int step = 1;
            while (hint + step < vec.size() && vec[hint + step] < target) {
                step *= 2;
            }
            right = std::min((int)vec.size() - 1, hint + step);
        } else {
            right = hint;
            int step = 1;
            while (hint - step >= 0 && vec[hint - step] > target) {
                step *= 2;
            }
            left = std::max(0, hint - step);
        }
    }

    while (left <= right) {
        int mid = left + (right - left) / 2;
        
        if (vec[mid] == target) {
            result = mid;
            right = mid - 1; 
        } else if (vec[mid] < target) {
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }
    
    return result;
}


std::vector<int> binarySearchArray(const std::vector<int>& vec, 
                                    const std::vector<int>& search_targets,
                                    int thread_num) {
    const int search_size = search_targets.size();
    std::vector<int> results(search_size);
    
    omp_set_num_threads(thread_num);
    
    // Define batch size for cache optimization
    // Smaller batches improve cache locality
    const int BATCH_SIZE = 1024;
    const int num_batches = (search_size + BATCH_SIZE - 1) / BATCH_SIZE;
    
    #pragma omp parallel
    {
        int thread_hint = 0;
        
        #pragma omp for schedule(dynamic, 1) nowait
        for (int batch = 0; batch < num_batches; batch++) {
            int batch_start = batch * BATCH_SIZE;
            int batch_end = std::min(batch_start + BATCH_SIZE, search_size);
            
            for (int i = batch_start; i < batch_end; i++) {
                int result = binarySearchWithHint(vec, search_targets[i], thread_hint);
                results[i] = result;

                if (result != -1) {
                    thread_hint = result;
                } else {

                    auto it = std::lower_bound(vec.begin(), vec.end(), search_targets[i]);
                    thread_hint = it - vec.begin();
                }
            }
        }
    }
    
    return results;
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
    
    // Create and sort the array
    std::vector<int> vec = createUniformVec(size);
    std::sort(vec.begin(), vec.end());
    
    // Generate search targets (10% of array size)
    const int search_size = size / 10;
    std::vector<int> search_targets(search_size);
    
    std::mt19937 gen(CSC4005_SEED);
    std::uniform_int_distribution<> dis(0, size - 1);
    
    // Randomly select search targets from the sorted array
    for (int i = 0; i < search_size; i++) {
        int idx = dis(gen);
        search_targets[i] = vec[idx];
    }
    // Sort search targets to exploit locality (optional optimization)
    std::sort(search_targets.begin(), search_targets.end());
    
    auto start_time = std::chrono::high_resolution_clock::now();
    
    std::vector<int> results = binarySearchArray(vec, search_targets, thread_num);
    
    auto end_time = std::chrono::high_resolution_clock::now();
    auto elapsed_time = std::chrono::duration_cast<std::chrono::milliseconds>(
        end_time - start_time);
    
    std::cout << "Parallel Array Binary Search Complete!" << std::endl;
    std::cout << "Execution Time: " << elapsed_time.count() << " milliseconds"
              << std::endl;
    
    checkSearchResult(vec, search_targets, results);
    
    return 0;
}

