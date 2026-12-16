#ifndef _OCTTREE_HPP
#define _OCTTREE_HPP

#include <cassert>
#include <limits>
#include <vector>
#include <functional>
#include <utility>
#include <type_traits>
#include <stack>
#include <queue>
#include <algorithm>
#include <cstddef>
#include <new>
#include <mutex>
#include <array>

#ifdef DEBUG_MODE
#include <iostream>
#endif // DEBUG_MODE

#include <spatial_ds/utils/raw_type.h>
#include <spatial_ds/utils/geometry.hpp>
#include <spatial_ds/SpatialDsError.hpp>

#define DIM 3
#define CHILDREN 8 // 2^DIM
#define PATH_END_DIRECTION (-1)
#define MAX_DEPTH 64

typedef size_t octnode_id_t;
typedef char direction_t;

template<typename T>
class OctTree
{
    template<typename U>
    class DistributedOctTree;
    template<typename U>
    friend class DistributedOctTree;

    using Raw_type = typename is_raw_type_defined<T>::type;
    using DefaultFilterFunction = std::function<bool(const T&)>;

public:
    class OctTreeNode
    {
        friend class OctTree;

        struct FreeSlot
        {
            FreeSlot *next;
        };

        // Nodes come from a per-thread cache of free slots, so trees can be built and
        // destroyed from several threads at once. A thread takes free slots from one
        // shared pool in batches and gives them back in batches (when its cache grows
        // large, and when it exits), so slots freed by one thread are reused by others.
        // The shared pool holds whole batches, so the lock is held for O(1) work.
        // Blocks are never returned to the system: a node may outlive the thread that
        // allocated it.
        class NodePool
        {
        public:
            NodePool() = default;

            NodePool(const NodePool &) = delete;
            NodePool &operator=(const NodePool &) = delete;

            ~NodePool()
            {
                if(this->free_list_ != nullptr)
                {
                    GetSharedPool().Push(Batch{this->free_list_, this->tail_, this->count_});
                }
            }

            void *Allocate(size_t size, size_t alignment)
            {
                if(this->free_list_ == nullptr)
                {
                    this->Refill(size, alignment);
                }
                FreeSlot *slot = this->free_list_;
                this->free_list_ = slot->next;
                if(--this->count_ == 0)
                {
                    this->tail_ = nullptr;
                }
                return slot;
            }

            void Deallocate(void *ptr, size_t size)
            {
                if(ptr == nullptr)
                {
                    return;
                }
                (void) size;
                FreeSlot *slot = static_cast<FreeSlot*>(ptr);
                slot->next = this->free_list_;
                this->free_list_ = slot;
                if(this->count_++ == 0)
                {
                    this->tail_ = slot;
                }
                if(this->count_ >= 2 * BATCH)
                {
                    this->GiveBack();
                }
            }

        private:
            static constexpr size_t BATCH = 4096;

            // A chain of free slots (first..last), and how many
            struct Batch
            {
                FreeSlot *first;
                FreeSlot *last;
                size_t count = 0;
            };

            struct SharedPool
            {
                void Push(const Batch &batch)
                {
                    const std::lock_guard<std::mutex> lock(this->mutex);
                    this->batches.push_back(batch);
                }

                bool Pop(Batch &batch)
                {
                    const std::lock_guard<std::mutex> lock(this->mutex);
                    if(this->batches.empty())
                    {
                        return false;
                    }
                    batch = this->batches.back();
                    this->batches.pop_back();
                    return true;
                }

                std::mutex mutex;
                std::vector<Batch> batches;
                std::vector<void*> blocks;
            };

            // Never destroyed: threads may give slots back during static destruction
            static SharedPool &GetSharedPool()
            {
                static SharedPool *shared = new SharedPool();
                return *shared;
            }

            // Takes a batch from the shared pool, or a new block
            void Refill(size_t slotSize, size_t alignment)
            {
                SharedPool &shared = GetSharedPool();
                Batch batch{nullptr, nullptr, 0};
                if(!shared.Pop(batch))
                {
                    // Nodes may be over-aligned (the bounding box holds AVX vectors), so the
                    // block and the slot stride must both honour the node alignment. Plain
                    // ::operator new only guarantees __STDCPP_DEFAULT_NEW_ALIGNMENT__, which
                    // makes the compiler's aligned vector stores fault.
                    const size_t stride = ((slotSize + alignment - 1) / alignment) * alignment;
                    char *block = static_cast<char*>(::operator new(stride * BATCH, std::align_val_t(alignment)));
                    for(size_t i = 0; i < BATCH; ++i)
                    {
                        FreeSlot *slot = reinterpret_cast<FreeSlot*>(block + i * stride);
                        slot->next = (i + 1 < BATCH)? reinterpret_cast<FreeSlot*>(block + (i + 1) * stride) : nullptr;
                    }
                    batch = Batch{reinterpret_cast<FreeSlot*>(block), reinterpret_cast<FreeSlot*>(block + (BATCH - 1) * stride), BATCH};
                    const std::lock_guard<std::mutex> lock(shared.mutex);
                    shared.blocks.push_back(block);
                }
                this->free_list_ = batch.first;
                this->tail_ = batch.last;
                this->count_ = batch.count;
            }

            // Gives all but BATCH of the cached slots to the shared pool
            void GiveBack()
            {
                FreeSlot *keepLast = this->free_list_;
                for(size_t i = 1; i < BATCH; ++i)
                {
                    keepLast = keepLast->next;
                }
                const Batch given{keepLast->next, this->tail_, this->count_ - BATCH};
                keepLast->next = nullptr;
                this->tail_ = keepLast;
                this->count_ = BATCH;
                GetSharedPool().Push(given);
            }

            FreeSlot *free_list_ = nullptr;
            FreeSlot *tail_ = nullptr; // the last slot of free_list_
            size_t count_ = 0;
        };

        static NodePool &GetNodePool()
        {
            thread_local NodePool pool;
            return pool;
        }

    public:
        static void *operator new(size_t size)
        {
            static_assert(sizeof(OctTreeNode) >= sizeof(FreeSlot), "OctTreeNode must fit a free-list pointer");
            return GetNodePool().Allocate(size, alignof(OctTreeNode));
        }

        static void *operator new(size_t size, std::align_val_t alignment)
        {
            static_assert(sizeof(OctTreeNode) >= sizeof(FreeSlot), "OctTreeNode must fit a free-list pointer");
            return GetNodePool().Allocate(size, static_cast<size_t>(alignment));
        }

        static void operator delete(void *ptr) noexcept
        {
            GetNodePool().Deallocate(ptr, sizeof(OctTreeNode));
        }

        static void operator delete(void *ptr, size_t size) noexcept
        {
            GetNodePool().Deallocate(ptr, size);
        }

        static void operator delete(void *ptr, std::align_val_t) noexcept
        {
            GetNodePool().Deallocate(ptr, sizeof(OctTreeNode));
        }

        static void operator delete(void *ptr, size_t size, std::align_val_t) noexcept
        {
            GetNodePool().Deallocate(ptr, size);
        }

        inline OctTreeNode(const T &ll, const T &ur): isLeaf(false), value((ll + ur)/2), boundingBox(BoundingBox<Raw_type>(ll, ur)), parent(nullptr), height(0), depth(0)
        {
            for(int i = 0; i < CHILDREN; i++)
            {
                this->children[i] = nullptr;
            }
        }

        inline OctTreeNode(const T &point): isLeaf(true), value(point), boundingBox(BoundingBox<Raw_type>(point, point)), parent(nullptr), height(0), depth(0)
        {
            for(int i = 0; i < CHILDREN; i++)
            {
                this->children[i] = nullptr;
            }
        }

        inline OctTreeNode(OctTreeNode &&other): isLeaf(other.isLeaf), value(other.value), boundingBox(other.boundingBox), height(other.height), depth(other.depth)
        {
            for(int i = 0; i < CHILDREN; i++)
            {
                this->children[i] = other.children[i];
                other.children[i] = nullptr;
            }
            this->parent = other.parent;
            other.parent = nullptr;
        }

        OctTreeNode(OctTreeNode *parent, int childNumber);

        virtual ~OctTreeNode() = default;
        
        template<typename U>
        int getChildNumberContaining(const U &point) const;

        template<typename U>
        const OctTreeNode *getChildContaining(const U &point) const{return this->children[this->getChildNumberContaining(point)];};

        virtual OctTreeNode *addLeafChild(int childIndex, const T &point);

        virtual OctTreeNode *createChild(int childNumber);

        #ifdef DEBUG_MODE
        inline void print() const
        {
            std::cout << this->value << ", BB: " << this->boundingBox.getLL() << ", " << this->boundingBox.getUR() << " (depth: " << this->depth << ", height: " << this->height << ")" << std::endl;
        }
        #endif // DEBUG_MODE

        bool isLeaf; // if a leaf
        T value; // if a leaf, that's a point value, and otherwise - the center of the bounding box
        BoundingBox<Raw_type> boundingBox; // the bounding box this node induces
        std::array<OctTreeNode*, CHILDREN> children; // if a leaf, all children are nullptr
        OctTreeNode *parent;
        int height; // height of a leaf is 0
        int depth; // depth of the root is 0
        octnode_id_t id;

    protected:
        void fixHeightsRecursively();
        void splitNode();
    };

protected:
    void deleteSubtree(OctTreeNode *node);

    template<typename U>
    const OctTreeNode *tryFind(const U &point) const;
    
    template<typename U>
    inline OctTreeNode *tryFind(const U &point){return const_cast<OctTreeNode*>(std::as_const(*this).tryFind(point));};

    template<typename U>
    const OctTreeNode *tryFindParent(const U &point) const;

    template<typename U>
    inline OctTreeNode *tryFindParent(const U &point){return const_cast<OctTreeNode*>(std::as_const(*this).tryFindParent(point));};

    template<typename U>
    OctTreeNode *tryInsert(const U &point, OctTreeNode *startHint = nullptr);

    // tryInsert below `start` without touching the tree's counters; counts the nodes it makes
    template<typename U>
    void insertBelow(OctTreeNode *start, const U &point, size_t &newNodes);

    #ifdef DEBUG_MODE
    void printHelper(const OctTreeNode *node, int indent) const;
    #endif // DEBUG_MODE

    void getAllDecendantsHelper(const OctTreeNode *node, std::vector<T> &result) const;

    inline std::vector<T> getAllDecendants(const OctTreeNode *node) const
    {
        std::vector<T> result;
        this->getAllDecendantsHelper(node, result);
        return result;
    };
    
    OctTreeNode *root;
    T ll, ur;
    size_t treeSize;
    size_t nodesNumber;
    // The stack of a search, one per thread, so a tree can be searched from several threads at once
    static std::vector<const OctTreeNode*> &SearchStack()
    {
        thread_local std::vector<const OctTreeNode*> stack;
        stack.clear();
        return stack;
    }

public:
    explicit OctTree(const T &ll, const T &ur): root(nullptr), treeSize(0), nodesNumber(0){this->setBounds(ll, ur);};

    template<typename InputIterator>
    explicit OctTree(const T &ll, const T &ur, const InputIterator &first, const InputIterator &last): OctTree(ll, ur)
    {
        for(InputIterator it = first; it != last; it++)
        {
            this->insert(*it);
        }
    };

    template<typename Container>
    inline OctTree(const T &ll, const T &ur, Container container): OctTree(ll, ur, container.begin(), container.end()){};

    inline explicit OctTree(): root(nullptr), treeSize(0), nodesNumber(0){};

    virtual inline ~OctTree(){this->deleteSubtree(this->getRoot());};

    template<typename U>
    const T &GetContainingNodeValue(const U &point) const;

    inline void clear()
    {
        this->deleteSubtree(this->getRoot());
        this->setRoot(nullptr);
        this->treeSize = 0;
        this->nodesNumber = 0;
    }
    
    template<typename U>
    inline bool insert(const U &point)
    {
        OctTreeNode *newNode = this->tryInsert(point);
        if(newNode != nullptr)
        {
            newNode->id = (this->nodesNumber++);
            this->treeSize++;
            return true;
        }
        return false;
    };

    template<typename U>
    inline bool find(const U &point) const{return this->tryFind(point) != nullptr;};

    template<typename U>
    inline T &findValue(const U &point)
    {
        OctTreeNode *node = this->tryFind(point);
        if(node == nullptr)
        {
            SpatialDsError eo("OctTree: could not find a point");
            eo.addEntry("Value", point);
            throw eo;
        }
        return node->value;
    }

    template<typename U>
    inline OctTreeNode *findNode(const U &point)
    {
        OctTreeNode *node = this->tryFind(point);
        if(node == nullptr)
        {
            SpatialDsError eo("OctTree: could not find a point");
            eo.addEntry("Value", point);
            throw eo;
        }
        return node;
    }

    template<typename U>
    const OctTreeNode *findNodeContainingBoundingBox(const BoundingBox<U> &boundingBox) const; // TODO: necessary? What about just find value of that node?

    template<typename U>
    inline T findParent(const U &point) const
    {
        const OctTreeNode *parent = this->tryFindParent(point);
        if(parent == nullptr)
        {
            SpatialDsError eo("OctTree: could not find a parent (is the tree empty or point out of boundaries?)");
            eo.addEntry("Value", point);
            throw eo;
        }
        return parent->value;
    };

    template<typename U>
    inline bool remove(const U &point)
    {
        OctTreeNode *node = this->tryFind(point);
        if(node == nullptr)
        {
            return false;
        }
        OctTreeNode *newParent = this->removeLeaf(node);
        if(newParent != nullptr)
        {
            newParent->fixHeightsRecursively();
        }
        this->treeSize--;
        return true;
    }

    OctTreeNode *removeLeaf(OctTreeNode *node);

    virtual inline OctTreeNode *getRoot(){return this->root;};

    virtual inline const OctTreeNode *getRoot() const{return this->root;};

    virtual inline void setRoot(OctTreeNode *other){this->root = other;};

    virtual void setBounds(const T &ll, const T &ur)
    {
        this->ll = ll;
        this->ur = ur;
        assert(this->getRoot() == nullptr);
        this->setRoot(new OctTreeNode(ll, ur));
        this->getRoot()->parent = nullptr;
    }

    const T &getLL() const{return this->ll;};
    const T &getUR() const{return this->ur;};

    #ifdef DEBUG_MODE
    void print() const{this->printHelper(this->getRoot(), 0);};
    #endif // DEBUG_MODE

    inline int getDepth() const
    {
        if(this->getRoot() == nullptr)
        {
            throw SpatialDsError("OctTree::getDepth: root is null");
        }
        return this->getRoot()->height;
    };

    inline size_t getSize() const{return this->treeSize;};

    /*! \brief Inserts `points`, as inserting them one by one would (a tree does not depend
        on the order of insertion), with the subtrees below depth `splitDepth` built at
        once: `parallelFor(n, task)` calls task(0), ..., task(n - 1), possibly concurrently.
        The tree must be empty and the points distinct and inside its bounds. */
    template<typename Container, typename ParallelFor>
    void insertParallel(const Container &points, const ParallelFor &parallelFor, int splitDepth = 3);

    //! \brief clear(), with the subtrees below depth `splitDepth` deleted at once (see insertParallel)
    template<typename ParallelFor>
    void clearParallel(const ParallelFor &parallelFor, int splitDepth = 3)
    {
        std::vector<OctTreeNode*> subtrees, top;
        std::vector<std::pair<OctTreeNode*, int>> stack;
        if(this->getRoot() != nullptr)
        {
            stack.emplace_back(this->getRoot(), 0);
        }
        while(!stack.empty())
        {
            const auto [node, depth] = stack.back();
            stack.pop_back();
            if(node->isLeaf or depth >= splitDepth)
            {
                subtrees.push_back(node);
                continue;
            }
            top.push_back(node);
            for(OctTreeNode *child : node->children)
            {
                if(child != nullptr)
                {
                    stack.emplace_back(child, depth + 1);
                }
            }
        }
        parallelFor(subtrees.size(), [&](size_t t) { this->deleteSubtree(subtrees[t]); });
        for(OctTreeNode *node : top)
        {
            delete node; // (its children are deleted)
        }
        this->setRoot(nullptr);
        this->treeSize = 0;
        this->nodesNumber = 0;
    }

    template<typename U, typename FilterFunction = DefaultFilterFunction>
    std::vector<T> range(const Sphere<U> &sphere, size_t N = std::numeric_limits<size_t>::max(), const FilterFunction &filter = [](const T&){return true;}) const;

    template<typename U, typename FilterFunction = DefaultFilterFunction>
    std::pair<T, typename T::coord_type> getClosestPointInSphere(const Sphere<U> &sphere, const T &point, const FilterFunction &filter = [](const T&){return true;}) const;

    const OctTreeNode *getNodeByDirections(const direction_t *directions = nullptr) const;

    template<typename U>
    std::pair<T, typename T::coord_type> getClosestPointInfo(const U &point, bool includeSelf = true) const;

    template<typename U>
    inline T closestPoint(const U &point, bool includeSelf = true) const{return this->getClosestPointInfo(point, includeSelf).first;};

    template<typename U>
    inline typename T::coord_type closestPointDistance(const U &point, bool includeSelf = true) const{return this->getClosestPointInfo(point, includeSelf).second;};

    template<typename U>
    std::vector<std::pair<T, typename T::coord_type>> getKClosestPoints(const U &point, size_t K, bool includeSelf = true) const;
};

template<typename T>
void OctTree<T>::deleteSubtree(OctTreeNode *node)
{
    if(node == nullptr)
    {
        return;
    }
    for(int i = 0; i < CHILDREN; i++)
    {
        this->deleteSubtree(node->children[i]);
    }
    delete node;
}

template<typename T>
OctTree<T>::OctTreeNode::OctTreeNode(OctTreeNode *parent, int childNumber): isLeaf(false), parent(parent), height(0), depth(0)
{
    assert(parent != nullptr);

    // determine box:
    Raw_type new_ll, new_ur;
    const Raw_type &parentLL = parent->boundingBox.getLL(), &parentUR = parent->boundingBox.getUR();
    for(int i = 0; i < DIM; i++)
    {
        if((childNumber >> ((DIM - 1) - i)) & 1)
        {
            new_ll[i] = (parentLL[i] + parentUR[i]) / 2;
            new_ur[i] = parentUR[i];
        }
        else
        {
            new_ll[i] = parentLL[i];
            new_ur[i] = (parentLL[i] + parentUR[i]) / 2;
        }
        this->value[i] = (new_ll[i] + new_ur[i]) / 2;
    }

    this->boundingBox.setBounds(new_ll, new_ur);

    for(int i = 0; i < CHILDREN; i++)
    {
        this->children[i] = nullptr;
    }
    this->fixHeightsRecursively();
}

template<typename T>
typename OctTree<T>::OctTreeNode *OctTree<T>::OctTreeNode::addLeafChild(int childIndex, const T &point)
{
    this->children[childIndex] = new OctTreeNode(point);
    this->children[childIndex]->parent = this;
    this->children[childIndex]->fixHeightsRecursively();
    return this->children[childIndex];
}

template<typename T>
typename OctTree<T>::OctTreeNode *OctTree<T>::OctTreeNode::createChild(int childNumber)
{
    assert(this->children[childNumber] == nullptr);
    this->children[childNumber] = new OctTreeNode(this, childNumber);
    return this->children[childNumber];
}

template<typename T>
template<typename U>
int OctTree<T>::OctTreeNode::getChildNumberContaining(const U &point) const
{
    assert(this->boundingBox.contains(point));
    int direction = 0;
    for(int i = 0; i < DIM; i++)
    {
        direction = (direction << 1) | ((this->value[i] < point[i])? 1 : 0);
    }
    return direction;
}

template<typename T>
template<typename U>
const typename OctTree<T>::OctTreeNode *OctTree<T>::tryFindParent(const U &point) const
{
    const OctTreeNode *current = this->getRoot();
    while(current != nullptr)
    {
        if(current->isLeaf)
        {
            return current;
        }
        // otherwise, determine the direction to go
        const OctTreeNode *nextChild = current->getChildContaining(point);
        if(nextChild == nullptr)
        {
            return current;
        }
        current = nextChild;
    }
    return nullptr;
}

template<typename T>
template<typename U>
const typename OctTree<T>::OctTreeNode *OctTree<T>::tryFind(const U &point) const
{
    const OctTreeNode *current = this->getRoot();
    while(current != nullptr)
    {
        if(current->isLeaf)
        {
            if(current->value == point)
            {
                return current;
            }
            return nullptr;
        }
        // otherwise, determine the direction to go
        current = current->getChildContaining(point);
    }
    return nullptr;
}

template<typename T>
template<typename U>
const typename OctTree<T>::OctTreeNode *OctTree<T>::findNodeContainingBoundingBox(const BoundingBox<U> &boundingBox) const
{
    const OctTreeNode *current = this->getRoot();
    const U &BB_center = (boundingBox.getLL() + boundingBox.getUR()) * 0.5;
    while(current != nullptr)
    {
        if(boundingBox.contains(current->boundingBox))
        {
            return current;
        }
        // otherwise, determine the direction to go
        current = current->getChildContaining(BB_center);
    }
    return nullptr;
}

// Propagates heights up to the first ancestor whose height already covers its child: above it no ancestor height
// changes, and no depth changes because only a leaf is ever reparented (splitNode) and an inner node's depth is
// fixed when the node is created.
template<typename T>
void OctTree<T>::OctTreeNode::fixHeightsRecursively()
{
    if(this->isLeaf)
    {
        this->height = 0;
    }
    if(this->parent != nullptr && this->parent->height < this->height + 1)
    {
        this->parent->height = this->height + 1;
        this->parent->fixHeightsRecursively();
    }
    this->depth = (this->parent == nullptr)? 0 : this->parent->depth + 1;
}

template<typename T>
void OctTree<T>::OctTreeNode::splitNode()
{
    assert(this->parent != nullptr);
    assert(this->isLeaf);

    // get my index
    int i;
    for(i = 0; i < CHILDREN; i++)
    {
        if(this == this->parent->children[i])
        {
            break;
        }
    }

    // this node is the `i`th child of its parent
    // replace it with a new (non-value) node, which will be our parent
    this->parent->children[i] = nullptr;
    this->parent->createChild(i);
    
    this->parent = this->parent->children[i];
    this->parent->isLeaf = false;
    
    int myIndex = this->parent->getChildNumberContaining(this->value);
    this->parent->children[myIndex] = this; 
    this->fixHeightsRecursively();
}

#ifdef DEBUG_MODE
template<typename T>
void OctTree<T>::printHelper(const OctTreeNode *node, int indent) const
{
    if(node == nullptr)
    {
        std::cout << "nullptr" << std::endl;
        return;
    }
    if(node->isLeaf)
    {
        std::cout << node->value << std::endl;
    }
    else
    {
        node->print();
    }
    int minNull = -1;
    for(int i = 0; i < CHILDREN - 1; i++)
    {
        if(node->children[i] != nullptr)
        {
            if(minNull != -1)
            {
                for(int j = 0; j < indent; j++) std::cout << "\t";
                if(minNull == i - 1)
                {
                    std::cout << "[" << i-1 << "] nullptr" << std::endl;
                }
                else
                {
                    std::cout << "[" << minNull << " - " << i-1 << "] nullptr" << std::endl;
                }
                minNull = -1;
            }
            for(int j = 0; j < indent; j++) std::cout << "\t";
            std::cout << "[" << i << "] ";
            this->printHelper(node->children[i], indent + 1);
        }
        else
        {
            if(minNull == -1) minNull = i;
        }
    }
    if(minNull == -1)
    {
        for(int j = 0; j < indent; j++) std::cout << "\t";
        std::cout << "[" << (CHILDREN - 1) << "] ";
        this->printHelper(node->children[CHILDREN - 1], indent + 1);
    }
    else
    {
        if(node->children[CHILDREN - 1] != nullptr)
        {
            for(int j = 0; j < indent; j++) std::cout << "\t";
            std::cout << "[" << minNull << " - " << (CHILDREN - 2) << "] nullptr" << std::endl;
            for(int j = 0; j < indent; j++) std::cout << "\t";
            std::cout << "[" << (CHILDREN - 1) << "] ";
            this->printHelper(node->children[CHILDREN - 1], indent + 1);
        }
        else
        {
            for(int j = 0; j < indent; j++) std::cout << "\t";
            std::cout << "[" << minNull << " - " << (CHILDREN - 1) << "] nullptr" << std::endl;
        }
    }
}
#endif // DEBUG_MODE

template<typename T>
template<typename U>
const T &OctTree<T>::GetContainingNodeValue(const U &point) const
{
    const OctTreeNode *node = this->root;
    while(node != nullptr && not node->isLeaf)
    {
        node = node->getChildContaining(point);
    }
    if(node == nullptr)
    {
        SpatialDsError eo("OctTree: No node containing the point found. This should generally not happen.");
        eo.addEntry("Point", point);
        throw eo;
    }
    return node->value;
}

template<typename T>
template<typename U>
typename OctTree<T>::OctTreeNode *OctTree<T>::tryInsert(const U &point, OctTreeNode *startHint)
{
    if(this->getRoot() == nullptr)
    {
        throw SpatialDsError("OctTree: root is null, the tree should be first configured with LL and UR");
    }
    if(!this->getRoot()->boundingBox.contains(point))
    {
        SpatialDsError eo("OctTree: Value is outside the bounding box of the OctTree");
        eo.addEntry("Point", point);
        eo.addEntry("Bounding box", this->getRoot()->boundingBox);
        throw eo;
    }

    OctTreeNode *current = (startHint == nullptr)? this->getRoot() : startHint;
    while(current != nullptr)
    {
        // if we reached a leaf with the value `v`, start splitting until `v` and `point` are not in the same rectangle
        while(current->isLeaf)
        {
            if(current->value == point)
            {
                return current;
            }
            current->splitNode();
            current = current->parent;
            current->id = (this->nodesNumber++);

            int childIndex = current->getChildNumberContaining(point);
            if(current->children[childIndex] == nullptr)
            {
                break;
            }
            current = current->children[childIndex];
        }
        // otherwise, determine the direction to go

        int childIndex = current->getChildNumberContaining(point);
        if(current->children[childIndex] == nullptr)
        {
            return current->addLeafChild(childIndex, point);
        }
        current = current->children[childIndex];
    }
    SpatialDsError eo("OctTree: A point could not be inserted to the OctTree");
    eo.addEntry("Point", point);
    throw eo;
}

template<typename T>
typename OctTree<T>::OctTreeNode *OctTree<T>::removeLeaf(OctTreeNode *node)
{
    // first, ensure it's indeed a leaf
    if(not node->isLeaf)
    {
        SpatialDsError eo("OctTree remove: node could not be deleted, since its not a left");
        eo.addEntry("value", node->value);
        throw eo;
    }
    this->nodesNumber--;
    OctTreeNode *newParent = nullptr;
    if(node->parent == nullptr)
    {
        // remove the root
        this->root = nullptr;
        newParent = nullptr;
    }
    else
    {
        OctTreeNode *parent = node->parent;
        int myIndex = -1;
        int numOfChildren = 0;
        for(int i = 0; i < CHILDREN; i++)
        {
            if(parent->children[i] != nullptr)
            {
                numOfChildren++;
            }
            if(parent->children[i] == node)
            {
                myIndex = i;
            }
        }
        if(myIndex == -1 || numOfChildren == 0)
        {
            throw SpatialDsError("OctTree remove: should not reach here");
        }
        parent->children[myIndex] = nullptr;
        numOfChildren -= 1;
        if(numOfChildren == 0)
        {
            // now a left
            parent->isLeaf = true;
        }
        if(parent->isLeaf)
        {
            newParent = this->removeLeaf(parent);
        }
        else
        {
            newParent = parent;
        }
    }
    delete node;
    return newParent;
}

template<typename T>
template<typename U, typename FilterFunction>
std::vector<T> OctTree<T>::range(const Sphere<U> &sphere, size_t N, const FilterFunction &filter) const
{
    std::vector<const OctTreeNode*> &nodes_stack = SearchStack();
    std::vector<T> result;
    size_t resultSize = 0;
    const OctTreeNode *root = this->getRoot();
    if(root == nullptr || !SphereBoxIntersection(root->boundingBox, sphere))
    {
        return result;
    }
    nodes_stack.push_back(root);

    while((not nodes_stack.empty()) and (resultSize < N))
    {
        const OctTreeNode *node = nodes_stack.back();
        nodes_stack.pop_back();

        // DO NOT CHANGE THIS LINE TO "if `node->value` is in `sphere`"
        // that is because a leaf does not necessarily have to be a point (it can be a box, as in `DistributedOctTree`)
        if(node->isLeaf)
        {
            if(filter(node->value))
            {
                result.push_back(node->value);
                resultSize++;
            }
        }
        else
        {
            for(int i = 0; i < CHILDREN; i++)
            {
                const OctTreeNode *child = node->children[i];
                if(child != nullptr && SphereBoxIntersection(child->boundingBox, sphere))
                {
                    nodes_stack.push_back(child);
                }
            }
        }
    }

    nodes_stack.clear();

    return result;
}

template<typename T>
template<typename U, typename FilterFunction>
std::pair<T, typename T::coord_type> OctTree<T>::getClosestPointInSphere(const Sphere<U> &sphere, const T &point, const FilterFunction &filter) const
{
    std::vector<const OctTreeNode*> &nodes_stack = SearchStack();
    T closestPoint;
    typename T::coord_type closestDistance = std::numeric_limits<typename T::coord_type>::max();

    const OctTreeNode *root = this->getRoot();
    if(root == nullptr || !SphereBoxIntersection(root->boundingBox, sphere))
    {
        return {closestPoint, closestDistance};
    }
    nodes_stack.push_back(root);

    while(not nodes_stack.empty())
    {
        const OctTreeNode *node = nodes_stack.back();
        nodes_stack.pop_back();

        if(node->isLeaf)
        {
            // calculate distance squared from the point value (not bounding box) to the query point
            typename T::coord_type dist = node->boundingBox.distanceSquared(point);
            if(dist < closestDistance && filter(node->value))
            {
                closestPoint = node->value;
                closestDistance = dist;
            }
        }
        else
        {
            for(int i = 0; i < CHILDREN; i++)
            {
                const OctTreeNode *child = node->children[i];
                if(child == nullptr) continue;
                typename T::coord_type dist = child->boundingBox.distanceSquared(point);
                if(dist < closestDistance && SphereBoxIntersection(child->boundingBox, sphere))
                {
                    nodes_stack.push_back(child);
                }
            }
        }
    }
    return {closestPoint, closestDistance};
}

template<typename T>
const typename OctTree<T>::OctTreeNode *OctTree<T>::getNodeByDirections(const direction_t *directions) const
{
    if(directions == nullptr)
    {
        return this->getRoot();
    }
    const OctTreeNode *current = this->getRoot();
    size_t i = 0;
    while(directions[i] != PATH_END_DIRECTION)
    {
        if(current == nullptr)
        {
            break;
        };
        current = current->children[directions[i]];
        i++;
    }

    if(current == nullptr)
    {
        current = this->getRoot();
        SpatialDsError eo("OctTree::getNodeByDirections: could not find the node");
        i = 0;
        while(directions[i] != PATH_END_DIRECTION)
        {

            eo.addEntry("dir" + std::to_string(i), directions[i]);
            if(current == nullptr)
            {
                eo.addEntry("Depth of null", i);
                break;
            }
            else
            {
                eo.addEntry("node" + std::to_string(i), current->value);
            }
            current = current->children[directions[i]];
            i++;
        }
        throw eo;
    }
    return current;
}

template<typename T>
void OctTree<T>::getAllDecendantsHelper(const OctTreeNode *node, std::vector<T> &result) const
{
    if(node == nullptr)
    {
        return;
    }
    if(node->isLeaf)
    {
        result.push_back(node->value);
    }
    for(int i = 0; i < CHILDREN; i++)
    {
        this->getAllDecendantsHelper(node->children[i], result);
    }
}

#define EPSILON 1e-12

template<typename T>
template<typename U>
std::pair<T, typename T::coord_type> OctTree<T>::getClosestPointInfo(const U &point, bool includeSelf) const
{
    // Use priority queue for better traversal order (closest nodes first)
    struct NodeDistancePair {
        const OctTreeNode* node;
        typename T::coord_type distSquared;
        
        bool operator>(const NodeDistancePair &other) const {
            return distSquared > other.distSquared;
        }
    };
    
    std::priority_queue<NodeDistancePair, std::vector<NodeDistancePair>, std::greater<NodeDistancePair>> pq;
    
    T closestPoint;
    typename T::coord_type closestDistanceSquared = std::numeric_limits<typename T::coord_type>::max();

    // quick good guess (only when point is inside the tree's bounding box)
    if(includeSelf and this->getRoot() != nullptr and this->getRoot()->boundingBox.contains(point))
    {
        const OctTreeNode* commonAncestor = this->tryFindParent(point);
        while(not commonAncestor->isLeaf)
        {
            // pick a child
            for(size_t i = 0; i < CHILDREN; i++)
            {
                if(commonAncestor->children[i] != nullptr)
                {
                    commonAncestor = commonAncestor->children[i];
                    break;
                }
            }
        }
        closestPoint = commonAncestor->value;
        typename T::coord_type containingDistanceSquared = (closestPoint[0] - point[0]) * (closestPoint[0] - point[0]) + (closestPoint[1] - point[1]) * (closestPoint[1] - point[1]) + (closestPoint[2] - point[2]) * (closestPoint[2] - point[2]);
        closestDistanceSquared = containingDistanceSquared;
    }
    if(this->getRoot() != nullptr)
    {
        typename T::coord_type rootDist = this->getRoot()->boundingBox.distanceSquared(point);
        pq.push({this->getRoot(), rootDist});
    }
    
    while(!pq.empty())
    {
        NodeDistancePair current = pq.top();
        pq.pop();
        
        const OctTreeNode *node = current.node;
        
        if(node == nullptr)
        {
            continue;
        }
        
        // Early termination: if this node's minimum distance is already worse than our best
        if(current.distSquared >= closestDistanceSquared)
        {
            continue;
        }
        
        if(node->isLeaf)
        {
            // Calculate actual distance to the point stored in leaf
            typename T::coord_type actualDistSquared = 0;
            typename T::coord_type diff_x = node->value[0] - point[0];
            typename T::coord_type diff_y = node->value[1] - point[1];
            typename T::coord_type diff_z = node->value[2] - point[2];
            actualDistSquared = diff_x * diff_x + diff_y * diff_y + diff_z * diff_z;
            
            if(not includeSelf and actualDistSquared < EPSILON * EPSILON)
            {
                // Skip if this is the same point and we don't want to include self
                continue;
            }
            
            if(actualDistSquared < closestDistanceSquared)
            {
                closestPoint = node->value;
                closestDistanceSquared = actualDistSquared;
            }
        }
        else
        {
            // Add children to priority queue with their distances
            for(int i = 0; i < CHILDREN; i++)
            {
                if(node->children[i] != nullptr)
                {
                    typename T::coord_type childDist = node->children[i]->boundingBox.distanceSquared(point);
                    // Only add if it could potentially be better than current best
                    if(childDist < closestDistanceSquared)
                    {
                        pq.push({node->children[i], childDist});
                    }
                }
            }
        }
    }

    return {closestPoint, sqrt(closestDistanceSquared)};
}

template<typename T>
template<typename U>
std::vector<std::pair<T, typename T::coord_type>> OctTree<T>::getKClosestPoints(const U &point, size_t K, bool includeSelf) const
{
    struct NodeDistancePair {
        const OctTreeNode* node;
        typename T::coord_type distSquared;

        bool operator>(const NodeDistancePair& other) const {
            return distSquared > other.distSquared;
        }
    };

    struct ResultPair {
        T value;
        typename T::coord_type distSquared;

        bool operator<(const ResultPair& other) const {
            return distSquared < other.distSquared;
        }
    };

    // Min-heap for tree traversal (closest bounding boxes first)
    std::priority_queue<NodeDistancePair, std::vector<NodeDistancePair>, std::greater<NodeDistancePair>> pq;
    // Max-heap for K best results (worst among the best is on top for quick eviction)
    std::priority_queue<ResultPair> bestK;

    auto worstBestDistSquared = [&]() -> typename T::coord_type {
        if(bestK.size() < K) return std::numeric_limits<typename T::coord_type>::max();
        return bestK.top().distSquared;
    };

    if(this->getRoot() != nullptr)
    {
        typename T::coord_type rootDist = this->getRoot()->boundingBox.distanceSquared(point);
        pq.push({this->getRoot(), rootDist});
    }

    while(!pq.empty())
    {
        NodeDistancePair current = pq.top();
        pq.pop();

        const OctTreeNode *node = current.node;

        if(node == nullptr)
        {
            continue;
        }

        if(current.distSquared >= worstBestDistSquared())
        {
            continue;
        }

        if(node->isLeaf)
        {
            typename T::coord_type diff_x = node->value[0] - point[0];
            typename T::coord_type diff_y = node->value[1] - point[1];
            typename T::coord_type diff_z = node->value[2] - point[2];
            typename T::coord_type actualDistSquared = diff_x * diff_x + diff_y * diff_y + diff_z * diff_z;

            if(not includeSelf and actualDistSquared < EPSILON * EPSILON)
            {
                continue;
            }

            if(actualDistSquared < worstBestDistSquared())
            {
                bestK.push({node->value, actualDistSquared});
                if(bestK.size() > K)
                {
                    bestK.pop();
                }
            }
        }
        else
        {
            for(int i = 0; i < CHILDREN; i++)
            {
                if(node->children[i] != nullptr)
                {
                    typename T::coord_type childDist = node->children[i]->boundingBox.distanceSquared(point);
                    if(childDist < worstBestDistSquared())
                    {
                        pq.push({node->children[i], childDist});
                    }
                }
            }
        }
    }

    std::vector<std::pair<T, typename T::coord_type>> result;
    result.reserve(bestK.size());
    while(!bestK.empty())
    {
        result.push_back({bestK.top().value, sqrt(bestK.top().distSquared)});
        bestK.pop();
    }
    std::reverse(result.begin(), result.end());
    return result;
}

template<typename T>
template<typename U>
void OctTree<T>::insertBelow(OctTreeNode *start, const U &point, size_t &newNodes)
{
    OctTreeNode *current = start;
    while(true)
    {
        // as in tryInsert: split a leaf until it and `point` are in different children
        while(current->isLeaf)
        {
            if(current->value == point)
            {
                return;
            }
            current->splitNode();
            current = current->parent;
            ++newNodes;
            const int childIndex = current->getChildNumberContaining(point);
            if(current->children[childIndex] == nullptr)
            {
                break;
            }
            current = current->children[childIndex];
        }
        const int childIndex = current->getChildNumberContaining(point);
        if(current->children[childIndex] == nullptr)
        {
            current->addLeafChild(childIndex, point);
            ++newNodes;
            return;
        }
        current = current->children[childIndex];
    }
}

template<typename T>
template<typename Container, typename ParallelFor>
void OctTree<T>::insertParallel(const Container &points, const ParallelFor &parallelFor, int splitDepth)
{
    OctTreeNode *root = this->getRoot();
    if(root == nullptr)
    {
        throw SpatialDsError("OctTree: root is null, the tree should be first configured with LL and UR");
    }
    if(this->treeSize != 0)
    {
        throw SpatialDsError("OctTree::insertParallel: the tree must be empty");
    }
    for(const auto &point : points)
    {
        if(!root->boundingBox.contains(point))
        {
            SpatialDsError eo("OctTree: Value is outside the bounding box of the OctTree");
            eo.addEntry("Point", point);
            eo.addEntry("Bounding box", root->boundingBox);
            throw eo;
        }
    }

    // The top `splitDepth` levels, one after another: a child with one point is a leaf
    // and one with more is an internal node, as inserting one by one makes them. Each
    // internal node at depth `splitDepth` is a task.
    struct Task
    {
        OctTreeNode *node;
        std::vector<size_t> points;
        size_t newNodes = 0;
    };
    std::vector<Task> tasks;
    std::vector<OctTreeNode*> topNodes; // the internal nodes made here, parents before children
    size_t topNewNodes = 0;
    const std::function<void(OctTreeNode*, const std::vector<size_t>&, int)> split =
        [&](OctTreeNode *node, const std::vector<size_t> &indices, int depth)
    {
        std::array<std::vector<size_t>, CHILDREN> byChild;
        for(const size_t i : indices)
        {
            byChild[node->getChildNumberContaining(points[i])].push_back(i);
        }
        for(int c = 0; c < CHILDREN; ++c)
        {
            if(byChild[c].empty())
            {
                continue;
            }
            ++topNewNodes;
            if(byChild[c].size() == 1)
            {
                node->addLeafChild(c, points[byChild[c].front()]);
                continue;
            }
            OctTreeNode *child = node->createChild(c);
            if(depth + 1 < splitDepth)
            {
                topNodes.push_back(child);
                split(child, byChild[c], depth + 1);
            }
            else
            {
                tasks.push_back(Task{child, std::move(byChild[c])});
            }
        }
    };
    std::vector<size_t> all(points.size());
    for(size_t i = 0; i < all.size(); ++i)
    {
        all[i] = i;
    }
    split(root, all, 0);

    // The subtrees, at once: a task's node is detached from its parent while it is built,
    // so nothing above it is written, then its depths are set from its own
    parallelFor(tasks.size(), [&](size_t t)
    {
        Task &task = tasks[t];
        OctTreeNode *parent = task.node->parent;
        const int depth = task.node->depth;
        task.node->parent = nullptr;
        for(const size_t i : task.points)
        {
            this->insertBelow(task.node, points[i], task.newNodes);
        }
        task.node->parent = parent;
        task.node->depth = depth;
        std::vector<OctTreeNode*> stack{task.node};
        while(!stack.empty())
        {
            OctTreeNode *node = stack.back();
            stack.pop_back();
            for(OctTreeNode *child : node->children)
            {
                if(child != nullptr)
                {
                    child->depth = node->depth + 1;
                    stack.push_back(child);
                }
            }
        }
    });

    // The heights of the top levels, children before parents
    for(auto it = topNodes.rbegin(); it != topNodes.rend(); ++it)
    {
        int height = 0;
        for(const OctTreeNode *child : (*it)->children)
        {
            if(child != nullptr)
            {
                height = std::max(height, child->height + 1);
            }
        }
        (*it)->height = height;
    }
    int rootHeight = 0;
    for(const OctTreeNode *child : root->children)
    {
        if(child != nullptr)
        {
            rootHeight = std::max(rootHeight, child->height + 1);
        }
    }
    root->height = rootHeight;

    // Node ids in the order of the tasks; the counters
    std::vector<size_t> idOffset(tasks.size() + 1, topNewNodes);
    for(size_t t = 0; t < tasks.size(); ++t)
    {
        idOffset[t + 1] = idOffset[t] + tasks[t].newNodes;
    }
    size_t topId = 0;
    std::vector<OctTreeNode*> stack{root};
    while(!stack.empty())
    {
        OctTreeNode *node = stack.back();
        stack.pop_back();
        for(OctTreeNode *child : node->children)
        {
            if(child == nullptr)
            {
                continue;
            }
            child->id = topId++;
            if(!child->isLeaf and child->depth < splitDepth)
            {
                stack.push_back(child);
            }
        }
    }
    parallelFor(tasks.size(), [&](size_t t)
    {
        size_t id = idOffset[t];
        std::vector<OctTreeNode*> nodes;
        for(OctTreeNode *child : tasks[t].node->children)
        {
            if(child != nullptr)
            {
                nodes.push_back(child);
            }
        }
        while(!nodes.empty())
        {
            OctTreeNode *node = nodes.back();
            nodes.pop_back();
            node->id = id++;
            for(OctTreeNode *child : node->children)
            {
                if(child != nullptr)
                {
                    nodes.push_back(child);
                }
            }
        }
    });
    this->nodesNumber = idOffset.back();
    this->treeSize = points.size();
}

#endif // _OCTTREE_HPP

