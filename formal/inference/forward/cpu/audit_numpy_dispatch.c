#define _GNU_SOURCE
#include <link.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>

typedef double Float64Lanes __attribute__((vector_size(64)));
static Float64Lanes (*svml_log)(Float64Lanes);

unsigned int la_version(unsigned int version) {
    return version;
}

unsigned int la_objopen(struct link_map *map, Lmid_t lmid, uintptr_t *cookie) {
    (void)lmid;
    *cookie = (uintptr_t)map;
    return LA_FLG_BINDTO | LA_FLG_BINDFROM;
}

static Float64Lanes record_log_call(Float64Lanes values) {
    static const char message[] = "NUMPY_TARGET __svml_log8_ha\n";
    (void)write(STDERR_FILENO, message, sizeof(message) - 1);
    return svml_log(values);
}

uintptr_t la_symbind64(Elf64_Sym *symbol, unsigned int index, uintptr_t *caller,
                      uintptr_t *owner, unsigned int *flags, const char *name) {
    (void)index;
    (void)flags;
    const struct link_map *module = (const struct link_map *)*caller;
    if (*caller == *owner && strstr(module->l_name, "_multiarray_umath") &&
        strcmp(name, "__svml_log8_ha") == 0) {
        svml_log = (Float64Lanes (*)(Float64Lanes))symbol->st_value;
        return (uintptr_t)record_log_call;
    }
    return symbol->st_value;
}
