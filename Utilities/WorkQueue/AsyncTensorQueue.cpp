#include "Utilities/WorkQueue/AsyncTensorQueue.h"
#include "DeepLearning/Implementation/ThorError.h"
#include "Utilities/Common/NotifiedWait.h"

using namespace ThorImplementation;

AsyncTensorQueue::AsyncTensorQueue() {
    queueOpen = false;
    this->queueSize = 0;
}

AsyncTensorQueue::AsyncTensorQueue(uint64_t queueSize, TensorDescriptor bufferDescriptor, TensorPlacement bufferPlacement) {
    std::unique_lock<std::mutex> lck(mtx);

    THOR_THROW_IF_FALSE(queueSize > 0);

    queueOpen = false;
    this->queueSize = queueSize;
    this->bufferDescriptor = bufferDescriptor;
    this->bufferPlacement = bufferPlacement;
}

AsyncTensorQueue::~AsyncTensorQueue() { close(); }

void AsyncTensorQueue::resize(uint64_t queueSize, TensorDescriptor bufferDescriptor, TensorPlacement bufferPlacement) {
    std::unique_lock<std::mutex> lck(mtx);

    THOR_THROW_IF_FALSE(queueOpen == false);
    THOR_THROW_IF_FALSE(queueSize > 0);

    this->queueSize = queueSize;
    this->bufferDescriptor = bufferDescriptor;
    this->bufferPlacement = bufferPlacement;
}

// By default the queue opens with num hardware threads - 1, and 4x this number of output buffers

void AsyncTensorQueue::open() {
    std::unique_lock<std::mutex> lck(mtx);
    THOR_THROW_IF_FALSE(queueOpen == false);
    THOR_THROW_IF_FALSE(queueSize > 0);

    allocateBuffers();
    queueOpen = true;
}

void AsyncTensorQueue::close() {
    std::unique_lock<std::mutex> lck(mtx);

    queueOpen = false;
    deallocateBuffers();

    notFull.notify_all();
    notEmpty.notify_all();
}

bool AsyncTensorQueue::getBufferToLoad(Tensor &bufferToLoad) {
    std::unique_lock<std::mutex> lck(mtx);

    waitForNotification(notFull, lck, kNotificationSafetyRecheckInterval, [&] { return !queueOpen || !emptyBuffers.empty(); });
    if (!queueOpen)
        return false;

    bufferToLoad = emptyBuffers.back();
    emptyBuffers.pop_back();
    loadingBuffers.insert(bufferToLoad);

    return true;
}

bool AsyncTensorQueue::bufferLoaded(Tensor loadedBuffer) {
    std::unique_lock<std::mutex> lck(mtx);

    if (!queueOpen)
        return false;

    THOR_THROW_IF_FALSE(loadingBuffers.count(loadedBuffer) == 1);
    loadingBuffers.erase(loadedBuffer);
    loadedBuffers.push_back(loadedBuffer);

    notEmpty.notify_one();

    return true;
}

bool AsyncTensorQueue::getBufferToUnload(Tensor &bufferToUnload) {
    std::unique_lock<std::mutex> lck(mtx);

    waitForNotification(notEmpty, lck, kNotificationSafetyRecheckInterval, [&] { return !queueOpen || !loadedBuffers.empty(); });
    if (!queueOpen)
        return false;

    bufferToUnload = loadedBuffers.front();
    loadedBuffers.pop_front();
    unloadingBuffers.insert(bufferToUnload);

    notFull.notify_one();

    return true;
}

bool AsyncTensorQueue::bufferUnloaded(Tensor unloadedBuffer) {
    std::unique_lock<std::mutex> lck(mtx);

    if (!queueOpen)
        return false;

    THOR_THROW_IF_FALSE(unloadingBuffers.count(unloadedBuffer) == 1);
    unloadingBuffers.erase(unloadedBuffer);
    emptyBuffers.push_back(unloadedBuffer);

    notFull.notify_one();

    return true;
}

bool AsyncTensorQueue::tryGetBufferToLoad(Tensor &bufferToLoad) {
    std::unique_lock<std::mutex> lck(mtx);

    if (!queueOpen)
        return false;

    if (!emptyBuffers.empty()) {
        bufferToLoad = emptyBuffers.back();
        emptyBuffers.pop_back();
        loadingBuffers.insert(bufferToLoad);
        return true;
    }
    return false;
}

bool AsyncTensorQueue::tryGetBufferToUnload(Tensor &bufferToUnload) {
    std::unique_lock<std::mutex> lck(mtx);

    if (!queueOpen)
        return false;

    if (!loadedBuffers.empty()) {
        bufferToUnload = loadedBuffers.front();
        loadedBuffers.pop_front();
        unloadingBuffers.insert(bufferToUnload);
        notFull.notify_one();
        return true;
    }
    return false;
}

bool AsyncTensorQueue::isFull() {
    std::unique_lock<std::mutex> lck(mtx);
    return emptyBuffers.empty();
}

bool AsyncTensorQueue::isEmpty() {
    std::unique_lock<std::mutex> lck(mtx);
    return loadedBuffers.empty();
}

bool AsyncTensorQueue::isOpen() {
    std::unique_lock<std::mutex> lck(mtx);
    return queueOpen;
}

int AsyncTensorQueue::occupancy() {
    std::unique_lock<std::mutex> lck(mtx);
    return loadedBuffers.size();
}

int AsyncTensorQueue::capacity() {
    std::unique_lock<std::mutex> lck(mtx);
    return queueSize;
}

AsyncTensorQueueSnapshot AsyncTensorQueue::snapshot() {
    std::unique_lock<std::mutex> lck(mtx);
    AsyncTensorQueueSnapshot state;
    state.empty = static_cast<int>(emptyBuffers.size());
    state.loading = static_cast<int>(loadingBuffers.size());
    state.loaded = static_cast<int>(loadedBuffers.size());
    state.unloading = static_cast<int>(unloadingBuffers.size());
    state.capacity = static_cast<int>(queueSize);
    return state;
}

// called only from locked methods
void AsyncTensorQueue::allocateBuffers() {
    THOR_THROW_IF_FALSE(queueSize > 0);

    for (uint64_t i = 0; i < queueSize; ++i) {
        emptyBuffers.emplace_back(bufferPlacement, bufferDescriptor);
    }
}

// called only from locked methods
void AsyncTensorQueue::deallocateBuffers() {
    THOR_THROW_IF_FALSE(queueOpen == false);

    // Buffers are reference counted, if and *ing buffers are being used externally, they will not be deallocated until they are no longer
    // referenced.
    emptyBuffers.clear();
    emptyBuffers.shrink_to_fit();
    loadingBuffers.clear();
    loadedBuffers.clear();
    loadedBuffers.shrink_to_fit();
    unloadingBuffers.clear();
}
