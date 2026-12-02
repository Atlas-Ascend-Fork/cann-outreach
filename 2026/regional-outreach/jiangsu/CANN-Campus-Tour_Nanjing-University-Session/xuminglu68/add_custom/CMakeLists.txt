cmake_minimum_required(VERSION 3.14)
project(add_customer)
add_library(add_customer SHARED
    op_host/add_customer_host.cpp
    op_kernel/add_customer_kernel.cpp
)