#!/usr/bin/env bash
# Build non-destructive CrossOver 26 / Sikarugir Wine 11.0 performance overlay:
#   1. Native Apple Silicon (arm64) wineserver (Mach MSync + real-time mach_message_pump, zero Rosetta 2)
#   2. WINEMSYNC_QLIMIT=1024 (MACH_PORT_QLIMIT_MAX default + clamped override)
#   3. Post-26.3.0 MSync contention & zero-syscall uncontended wake patchset (dappermint/winecx 8df1826853..6d316146c2)
#   4. Late-2026 ntdll/sync.c 1024-queue bit-mixed adaptive Acquire/Release futex patchset (marzent/winecx 6f223e96c3..b4218cab03)
#   5. User-space 1 GHz RDTSC RtlQueryPerformanceCounter, 128B futex_queue + zero-lock SRWLOCK wake,
#      lazy msync_wait_objs NtQuerySystemTime + lock-free static shm_addrs, and zero-atomic per-thread heap magazine
#   6. Proton bleeding-edge (Oct-Dec 2026) backports: zero-RPC MSync IOCP zero-timeout polls, RtlWaitOnAddress
#      entry release race fix, cached .mrdata exception directory table, 60s threadpool worker timeout +
#      TpSetPoolWorkerThreadIdleTimeout, SetCursorPos WM_MOUSEMOVE throttle, rawinput event watch, and TZ year cache
#
# Preserves 100% wire-protocol compatibility (SERVER_PROTOCOL_VERSION 931, 307 opcodes including
# client-side flush_key / flush_key_done and d3dkmt_*) and WINEDLLPATH_* prepend hooks for Sikarugir Wine 11.0.
set -euo pipefail

STACK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PATCH_DIR="$STACK_DIR/patches/wine-cx26-opt"
SIKARUGIR_APP="${SIKARUGIR_APP:-$HOME/Applications/Sikarugir/Steam.app}"
SIKARUGIR_WINE="${SIKARUGIR_WINE:-$SIKARUGIR_APP/Contents/SharedSupport/wine}"
OUT_DIR="${OUT_DIR:-$STACK_DIR/wine-cx26-opt}"
WINECX_REPO="${WINECX_REPO:-https://github.com/dappermint/winecx.git}"
WINECX_BRANCH="${WINECX_BRANCH:-crossover-26.3.0}"

if [[ ! -d "$SIKARUGIR_WINE/lib/wine" ]]; then
    echo "ERROR: Sikarugir Wine root not found at: $SIKARUGIR_WINE" >&2
    exit 1
fi

TMPDIR_WORK="${WORK_DIR:-$(mktemp -d "${TMPDIR:-/tmp}/sikarugir-cx26-opt.XXXXXX")}"
if [[ "${KEEP_BUILD:-0}" != "1" && -z "${WORK_DIR:-}" ]]; then
    trap 'rm -rf "$TMPDIR_WORK"' EXIT
fi
echo "[build-cx26-opt] Build workspace: $TMPDIR_WORK"

if [[ ! -d "$TMPDIR_WORK/wine-src/.git" ]]; then
    echo "[build-cx26-opt] Cloning $WINECX_REPO ($WINECX_BRANCH)..."
    git clone --depth 1 --branch "$WINECX_BRANCH" "$WINECX_REPO" "$TMPDIR_WORK/wine-src"
fi

echo "[build-cx26-opt] Applying post-26.3.0 MSync, futex, QPC & heap optimization patches..."
(
    cd "$TMPDIR_WORK/wine-src"
    git reset --hard HEAD >/dev/null
    git clean -fd >/dev/null
    for p in "$PATCH_DIR"/[0-9][0-9]-*.patch; do
        echo "  applying $(basename "$p")"
        git apply --check "$p"
        git apply "$p"
    done
)

echo "[build-cx26-opt] Applying Sikarugir Wine 11.0 protocol-931 & ARM64 wineserver compatibility..."
python3 - "$TMPDIR_WORK/wine-src" << 'PY'
import re
import sys
from pathlib import Path

root = Path(sys.argv[1])

# 1. server/protocol.def: client-side flush_key + flush_key_done (opcode 90, 307 total requests)
proto = root / "server/protocol.def"
s = proto.read_text()
old_proto = """/* Flush a registry key */
@REQ(flush_key)
    obj_handle_t hkey;         /* handle to the key */
@END"""
new_proto = """/* Flush a registry key */
@REQ(flush_key)
    obj_handle_t hkey;         /* handle to the key */
@REPLY
    abstime_t   timestamp_counter; /* branch last change timestamp counter */
    data_size_t total;             /* total length needed for data */
    int         branch_count;      /* number of registry branches to flush */
    VARARG(data,bytes);            /* registry data */
@END


/* Clear KEY_DIRTY after key flush */
@REQ(flush_key_done)
    abstime_t    timestamp_counter; /* timestamp counter returned from flush_key */
    int          branch;            /* saved registry branch id */
@END"""
assert old_proto in s, "flush_key block not found in server/protocol.def"
proto.write_text(s.replace(old_proto, new_proto, 1))

# 2. server/registry.c: client-side flush_key / flush_key_done + WINESERVER_X86_64_CLIENTS
reg = root / "server/registry.c"
rs = reg.read_text()

rs = rs.replace(
    "    struct list       notify_list; /* list of notifications */\n};",
    "    struct list       notify_list; /* list of notifications */\n    abstime_t         timestamp_counter; /* timestamp counter at last change */\n};",
    1,
)
rs = rs.replace(
    "#define MAX_VALUE_LEN 16383  /* max. length of a value name */\n",
    "#define MAX_VALUE_LEN 16383  /* max. length of a value name */\n\nstatic abstime_t change_timestamp_counter;\n",
    1,
)
rs = rs.replace(
    "            key->modif       = modif;\n            list_init( &key->notify_list );",
    "            key->modif       = modif;\n            key->timestamp_counter = 0;\n            list_init( &key->notify_list );",
    1,
)

old_dirty = """/* mark a key and all its parents as dirty (modified) */
static void make_dirty( struct key *key )
{
    while (key)
    {
        if (key->flags & (KEY_DIRTY|KEY_VOLATILE)) return;  /* nothing to do */
        key->flags |= KEY_DIRTY;
        key = get_parent( key );
    }
}

/* mark a key and all its subkeys as clean (not modified) */
static void make_clean( struct key *key )
{
    int i;

    if (key->flags & KEY_VOLATILE) return;
    if (!(key->flags & KEY_DIRTY)) return;
    key->flags &= ~KEY_DIRTY;
    for (i = 0; i <= key->last_subkey; i++) make_clean( key->subkeys[i] );
}"""
new_dirty = """/* mark a key and all its parents as dirty (modified) */
static void make_dirty( struct key *key )
{
    ++change_timestamp_counter;
    while (key)
    {
        if (key->flags & (KEY_DIRTY|KEY_VOLATILE)) return;  /* nothing to do */
        key->flags |= KEY_DIRTY;
        key->timestamp_counter = change_timestamp_counter;
        key = get_parent( key );
    }
}

/* mark a key and all its subkeys as clean (not modified) */
static void make_clean( struct key *key, abstime_t timestamp_counter )
{
    int i;

    if (key->flags & KEY_VOLATILE) return;
    if (!(key->flags & KEY_DIRTY)) return;
    if (key->timestamp_counter <= timestamp_counter) key->flags &= ~KEY_DIRTY;
    for (i = 0; i <= key->last_subkey; i++) make_clean( key->subkeys[i], timestamp_counter );
}"""
assert old_dirty in rs, "make_dirty/make_clean block not found in server/registry.c"
rs = rs.replace(old_dirty, new_dirty, 1)

assert "if (ret) make_clean( key );" in rs, "make_clean call not found in save_branch"
rs = rs.replace("if (ret) make_clean( key );", "if (ret) make_clean( key, key->timestamp_counter );", 1)

# Disable periodic 30s server-side save timer so wineserver never stalls clients writing .reg files
assert "    /* start the periodic save timer */\n    set_periodic_save_timer();\n" in rs
rs = rs.replace("    /* start the periodic save timer */\n    set_periodic_save_timer();\n", "", 1)

assert "#elif defined(__x86_64__)" in rs, "init_supported_machines __x86_64__ not found"
rs = rs.replace("#elif defined(__x86_64__)", "#elif defined(__x86_64__) || defined(WINESERVER_X86_64_CLIENTS)", 1)

old_flush_handler = """/* flush a registry key */
DECL_HANDLER(flush_key)
{
    struct key *key = get_hkey_obj( req->hkey, 0 );
    if (key)
    {
        /* we don't need to do anything here with the current implementation */
        release_object( key );
    }
}"""
new_flush_handler = """static data_size_t serialize_value( const struct key_value *value, char *buf )
{
    data_size_t size;

    size = sizeof(data_size_t) + value->namelen + sizeof(unsigned int) + sizeof(data_size_t) + value->len;
    if (!buf) return size;

    *(data_size_t *)buf = value->namelen;
    buf += sizeof(data_size_t);
    memcpy( buf, value->name, value->namelen );
    buf += value->namelen;

    *(unsigned int *)buf = value->type;
    buf += sizeof(unsigned int);

    *(data_size_t *)buf = value->len;
    buf += sizeof(data_size_t);
    memcpy( buf, value->data, value->len );

    return size;
}

static data_size_t serialize_key( const struct key *key, char *buf )
{
    data_size_t size;
    int subkey_count, i;

    if (key->flags & KEY_VOLATILE) return 0;

    size = sizeof(data_size_t) + key->obj.name->len + sizeof(data_size_t) + key->classlen + sizeof(int) + sizeof(int)
           + sizeof(unsigned int) + sizeof(timeout_t);
    for (i = 0; i <= key->last_value; i++)
        size += serialize_value( &key->values[i], buf ? buf + size : NULL );
    subkey_count = 0;
    for (i = 0; i <= key->last_subkey; i++)
    {
        if (key->subkeys[i]->flags & KEY_VOLATILE) continue;
        size += serialize_key( key->subkeys[i], buf ? buf + size : NULL );
        ++subkey_count;
    }
    if (!buf) return size;

    *(data_size_t *)buf = key->obj.name->len;
    buf += sizeof(data_size_t);
    memcpy( buf, key->obj.name->name, key->obj.name->len );
    buf += key->obj.name->len;

    *(data_size_t *)buf = key->classlen;
    buf += sizeof(data_size_t);
    memcpy( buf, key->class, key->classlen );
    buf += key->classlen;

    *(int *)buf = key->last_value + 1;
    buf += sizeof(int);

    *(int *)buf = subkey_count;
    buf += sizeof(int);

    *(unsigned int *)buf = key->flags & KEY_SYMLINK;
    buf += sizeof(unsigned int);

    *(timeout_t *)buf = key->modif;

    return size;
}

static data_size_t serialize_branch_registry( const struct key *key, char *buf )
{
    int *parent_count = NULL;
    const struct key *parent;
    data_size_t size;

    size = sizeof(int) + sizeof(int);
    if (buf)
    {
        *(int *)buf = prefix_type;
        buf += sizeof(int);
        parent_count = (int *)buf;
        buf += sizeof(int);
        *parent_count = 0;
    }

    parent = key;
    do
    {
        size += sizeof(data_size_t) + parent->obj.name->len;
        if (!buf) continue;
        ++*parent_count;
        *(data_size_t *)buf = parent->obj.name->len;
        buf += sizeof(data_size_t);
        memcpy( buf, parent->obj.name->name, parent->obj.name->len );
        buf += parent->obj.name->len;
    } while ((parent = get_parent( parent )));

    size += serialize_key( key, buf );
    return size;
}

static void find_branches_for_key( struct key *key, int *branches, int *branch_count )
{
    struct key *k;
    int i;

    *branch_count = 0;
    for (i = 0; i < save_branch_count; i++)
    {
        k = save_branch_info[i].key;
        while ((k = get_parent(k)))
        {
            if (k != key) continue;
            branches[(*branch_count)++] = i;
            break;
        }
    }

    if (*branch_count) return;

    do
    {
        for (i = 0; i < save_branch_count; i++)
        {
            if (key != save_branch_info[i].key) continue;
            branches[(*branch_count)++] = i;
            return;
        }
    } while ((key = get_parent( key )));
}

/* return registry branches snapshot data for flushing key */
DECL_HANDLER(flush_key)
{
    struct key *key = get_hkey_obj( req->hkey, 0 );
    int branches[3], branch_count = 0, i, path_len;
    char *data;

    if (!key) return;

    reply->total = 0;
    reply->branch_count = 0;
    if ((key->flags & KEY_DIRTY) && !(key->flags & KEY_VOLATILE))
        find_branches_for_key( key, branches, &branch_count );
    release_object( key );

    reply->timestamp_counter = change_timestamp_counter;
    for (i = 0; i < branch_count; ++i)
    {
        if (!(save_branch_info[branches[i]].key->flags & KEY_DIRTY)) continue;
        ++reply->branch_count;
        path_len = strlen( save_branch_info[branches[i]].filename ) + 1;
        reply->total += sizeof(int) + sizeof(int) + path_len + serialize_branch_registry( save_branch_info[branches[i]].key, NULL );
    }
    if (reply->total > get_reply_max_size())
    {
        set_error( STATUS_BUFFER_TOO_SMALL );
        return;
    }

    if (!(data = set_reply_data_size( reply->total ))) return;

    for (i = 0; i < branch_count; ++i)
    {
        if (!(save_branch_info[branches[i]].key->flags & KEY_DIRTY)) continue;
        *(int *)data = branches[i];
        data += sizeof(int);
        path_len = strlen( save_branch_info[branches[i]].filename ) + 1;
        *(int *)data = path_len;
        data += sizeof(int);
        memcpy( data, save_branch_info[branches[i]].filename, path_len );
        data += path_len;
        data += serialize_branch_registry( save_branch_info[branches[i]].key, data );
    }
}

/* clear dirty state after successful registry branch flush */
DECL_HANDLER(flush_key_done)
{
    if (req->branch >= 0 && req->branch < save_branch_count)
        make_clean( save_branch_info[req->branch].key, req->timestamp_counter );
    else
        set_error( STATUS_INVALID_PARAMETER );
}"""
assert old_flush_handler in rs, "DECL_HANDLER(flush_key) not found in server/registry.c"
rs = rs.replace(old_flush_handler, new_flush_handler, 1)
reg.write_text(rs)

# 3. dlls/ntdll/unix/registry.c: client-side NtFlushKey matching Sikarugir Wine 11.0
ntreg = root / "dlls/ntdll/unix/registry.c"
nrs = ntreg.read_text()
nrs = nrs.replace(
    "#include <string.h>\n",
    "#include <string.h>\n#include <stdio.h>\n#include <ctype.h>\n#include <unistd.h>\n#include <errno.h>\n#include <fcntl.h>\n#include <sys/stat.h>\n",
    1,
)
old_ntflush = """/******************************************************************************
 *              NtFlushKey  (NTDLL.@)
 */
NTSTATUS WINAPI NtFlushKey( HANDLE key )
{
    unsigned int ret;

    TRACE( "key=%p\\n", key );

    SERVER_START_REQ( flush_key )
    {
\treq->hkey = wine_server_obj_handle( key );
\tret = wine_server_call( req );
    }
    SERVER_END_REQ;
    return ret;
}"""
new_ntflush = """enum prefix_type { PREFIX_UNKNOWN, PREFIX_32BIT, PREFIX_64BIT };
#define TICKS_PER_SEC 10000000
static const timeout_t ticks_1601_to_1970 = (timeout_t)86400 * (369 * 365 + 89) * TICKS_PER_SEC;

static int dump_strW( const WCHAR *str, data_size_t len, FILE *f, const char escape[2] )
{
    static const char escapes[32] = ".......abtnvfr.............e....";
    char buffer[256];
    char *pos = buffer;
    int count = 0;

    for (len /= sizeof(WCHAR); len; str++, len--)
    {
        if (pos > buffer + sizeof(buffer) - 8)
        {
            fwrite( buffer, pos - buffer, 1, f );
            count += pos - buffer;
            pos = buffer;
        }
        if (*str > 127)
        {
            if (len > 1 && str[1] < 128 && isxdigit( (char)str[1] ))
                pos += sprintf( pos, "\\\\x%04x", *str );
            else
                pos += sprintf( pos, "\\\\x%x", *str );
            continue;
        }
        if (*str < 32)
        {
            if (!*str && len == 1) continue;
            if (escapes[*str] != '.')
                pos += sprintf( pos, "\\\\%c", escapes[*str] );
            else if (len > 1 && str[1] >= '0' && str[1] <= '7')
                pos += sprintf( pos, "\\\\%03o", *str );
            else
                pos += sprintf( pos, "\\\\%o", *str );
            continue;
        }
        if (*str == '\\\\' || *str == escape[0] || *str == escape[1]) *pos++ = '\\\\';
        *pos++ = *str;
    }
    fwrite( buffer, pos - buffer, 1, f );
    count += pos - buffer;
    return count;
}

struct saved_key
{
    data_size_t namelen;
    WCHAR *name;
    data_size_t classlen;
    WCHAR *class_name;
    int value_count;
    int subkey_count;
    unsigned int is_symlink;
    timeout_t modif;
    struct saved_key *parent;
};

static char *fill_saved_key( struct saved_key *key, struct saved_key *parent, char *data )
{
    key->parent = parent;
    key->namelen = *(data_size_t *)data;
    data += sizeof(data_size_t);
    key->name = (WCHAR *)data;
    data += key->namelen;
    key->classlen = *(data_size_t *)data;
    data += sizeof(data_size_t);
    key->class_name = (WCHAR *)data;
    data += key->classlen;
    key->value_count = *(int *)data;
    data += sizeof(int);
    key->subkey_count = *(int *)data;
    data += sizeof(int);
    key->is_symlink = *(unsigned int *)data;
    data += sizeof(unsigned int);
    key->modif = *(timeout_t *)data;
    data += sizeof(timeout_t);
    return data;
}

static char *dump_parents( char *data, FILE *f, int count )
{
    data_size_t len;
    WCHAR *name;

    len = *(data_size_t *)data;
    data += sizeof(data_size_t);
    name = (WCHAR *)data;
    data += len;
    if (count > 1)
    {
        data = dump_parents( data, f, count - 1 );
        fprintf( f, "\\\\\\\\" );
    }
    dump_strW( name, len, f, "[]" );
    return data;
}

static void dump_path( const struct saved_key *key, const struct saved_key *base, FILE *f )
{
    if (key->parent && key->parent != base)
    {
        dump_path( key->parent, base, f );
        fprintf( f, "\\\\\\\\" );
    }
    dump_strW( key->name, key->namelen, f, "[]" );
}

static char *dump_value( char *data, FILE *f )
{
    unsigned int i, dw;
    int count;
    data_size_t namelen, valuelen;
    char *valuedata;
    WCHAR *name;
    unsigned int type;

    namelen = *(data_size_t *)data;
    data += sizeof(data_size_t);
    name = (WCHAR *)data;
    data += namelen;
    type = *(unsigned int *)data;
    data += sizeof(unsigned int);
    valuelen = *(data_size_t *)data;
    data += sizeof(data_size_t);
    valuedata = data;
    data += valuelen;

    if (namelen)
    {
        fputc( '\\"', f );
        count = 2 + dump_strW( name, namelen, f, "\\"\\"" );
        fputc( '\\"', f );
    }
    else
    {
        fputc( '@', f );
        count = 1;
    }
    fputc( '=', f );
    count++;

    switch (type)
    {
    case REG_SZ:
    case REG_EXPAND_SZ:
    case REG_MULTI_SZ:
        if (valuelen >= sizeof(WCHAR) && !(valuelen % sizeof(WCHAR)))
        {
            WCHAR *str = (WCHAR *)valuedata;
            if (type != REG_MULTI_SZ && !str[valuelen / sizeof(WCHAR) - 1])
            {
                if (type == REG_EXPAND_SZ) fprintf( f, "str(2):" );
                fputc( '\\"', f );
                dump_strW( str, valuelen - sizeof(WCHAR), f, "\\"\\"" );
                fprintf( f, "\\"\\n" );
                break;
            }
        }
        /* fall through */
    default:
        if (type == REG_DWORD && valuelen == sizeof(dw))
        {
            memcpy( &dw, valuedata, sizeof(dw) );
            fprintf( f, "dword:%08x\\n", dw );
            break;
        }
        if (type == REG_BINARY) count += fprintf( f, "hex:" );
        else count += fprintf( f, "hex(%x):", type );
        for (i = 0; i < valuelen; i++)
        {
            count += fprintf( f, "%02x", (unsigned char)valuedata[i] );
            if (i < valuelen - 1)
            {
                fputc( ',', f );
                if (++count > 76)
                {
                    fprintf( f, "\\\\\\n  " );
                    count = 2;
                }
            }
        }
        fputc( '\\n', f );
        break;
    }
    return data;
}

static char *save_subkeys( struct saved_key *key, const struct saved_key *base, char *data, FILE *f )
{
    struct saved_key subkey;
    int i;

    if ((key->value_count > 0) || key->is_symlink || key->classlen || (key != base && !key->subkey_count))
    {
        fprintf( f, "\\n[" );
        if (key != base) dump_path( key, base, f );
        fprintf( f, "] %u\\n", (unsigned int)((key->modif - ticks_1601_to_1970) / TICKS_PER_SEC) );
        fprintf( f, "#time=%x%08x\\n", (unsigned int)(key->modif >> 32), (unsigned int)key->modif );
        if (key->classlen)
        {
            fprintf( f, "#class=\\"" );
            dump_strW( key->class_name, key->classlen, f, "\\"\\"" );
            fprintf( f, "\\"\\n" );
        }
        if (key->is_symlink) fputs( "#link\\n", f );
        for (i = 0; i < key->value_count; i++) data = dump_value( data, f );
    }
    for (i = 0; i < key->subkey_count; i++)
    {
        data = fill_saved_key( &subkey, key, data );
        data = save_subkeys( &subkey, base, data, f );
    }
    return data;
}

static char *save_all_subkeys( char *data, FILE *f )
{
    enum prefix_type pfx_type;
    struct saved_key key;
    int parent_count;

    pfx_type = *(int *)data;
    data += sizeof(int);
    parent_count = *(int *)data;
    data += sizeof(int);

    fprintf( f, "WINE REGISTRY Version 2\\n" );
    fprintf( f, ";; All keys relative to " );
    data = dump_parents( data, f, parent_count );
    fprintf( f, "\\n" );

    switch (pfx_type)
    {
    case PREFIX_32BIT: fprintf( f, "\\n#arch=win32\\n" ); break;
    case PREFIX_64BIT: fprintf( f, "\\n#arch=win64\\n" ); break;
    default: break;
    }

    data = fill_saved_key( &key, NULL, data );
    return save_subkeys( &key, &key, data, f );
}

static unsigned int save_registry_branch( char **data )
{
    char *tmp = NULL, *filename, *path = NULL;
    int fd = -1, count = 0, path_len;
    unsigned int ret = STATUS_ACCESS_DENIED;
    struct stat st;
    FILE *f;

    path_len = *(int *)*data;
    *data += sizeof(int);
    filename = *data;
    *data += path_len;

    path = malloc( strlen( config_dir ) + 1 + path_len );
    if (!path) return STATUS_NO_MEMORY;
    sprintf( path, "%s/%s", config_dir, filename );

    if ((fd = open( path, O_WRONLY )) != -1)
    {
        if (!fstat( fd, &st ) && (!st.st_size || !S_ISREG( st.st_mode )))
        {
            if ((f = fdopen( fd, "w" )))
            {
                *data = save_all_subkeys( *data, f );
                if (!fclose( f )) ret = STATUS_SUCCESS;
            }
            else close( fd );
            free( path );
            return ret;
        }
        close( fd );
    }

    tmp = malloc( strlen( config_dir ) + 32 );
    if (!tmp)
    {
        free( path );
        return STATUS_NO_MEMORY;
    }
    for (;;)
    {
        sprintf( tmp, "%s/reg%lx%04x.tmp", config_dir, (long)getpid(), count++ );
        if ((fd = open( tmp, O_CREAT | O_EXCL | O_WRONLY, 0666 )) != -1) break;
        if (errno != EEXIST) goto done;
    }

    if (!(f = fdopen( fd, "w" )))
    {
        close( fd );
        unlink( tmp );
        goto done;
    }
    *data = save_all_subkeys( *data, f );
    if (fclose( f ))
    {
        unlink( tmp );
        goto done;
    }
    if (rename( tmp, path ) == -1) unlink( tmp );
    else ret = STATUS_SUCCESS;

done:
    free( tmp );
    free( path );
    return ret;
}

/******************************************************************************
 *              NtFlushKey  (NTDLL.@)
 */
NTSTATUS WINAPI NtFlushKey( HANDLE key )
{
    unsigned int ret;
    char *data = NULL, *curr_data;
    data_size_t size;
    abstime_t timestamp_counter;
    int i, branch_count, branch;
    OBJECT_ATTRIBUTES attr;
    UNICODE_STRING name_str;
    WCHAR mutex_nameW[64];
    char mutex_name[64];
    HANDLE mutex;

    TRACE( "key=%p\\n", key );

    snprintf( mutex_name, sizeof(mutex_name), "\\\\Sessions\\\\%u\\\\BaseNamedObjects\\\\__wine_regkey_flush",
              (unsigned int)NtCurrentTeb()->Peb->SessionId );
    ascii_to_unicode( mutex_nameW, mutex_name, strlen( mutex_name ) + 1 );
    init_unicode_string( &name_str, mutex_nameW );
    InitializeObjectAttributes( &attr, &name_str, OBJ_OPENIF, NULL, NULL );
    ret = NtCreateMutant( &mutex, MUTEX_ALL_ACCESS, &attr, FALSE );
    if (NT_ERROR(ret)) return ret;
    NtWaitForSingleObject( mutex, FALSE, NULL );

    size = 4096;
    for (;;)
    {
        if (!(data = malloc( size )))
        {
            ret = STATUS_NO_MEMORY;
            goto done;
        }
        SERVER_START_REQ( flush_key )
        {
            req->hkey = wine_server_obj_handle( key );
            wine_server_set_reply( req, data, size );
            ret = wine_server_call( req );
            size = reply->total;
            timestamp_counter = reply->timestamp_counter;
            branch_count = reply->branch_count;
        }
        SERVER_END_REQ;
        if (!ret || ret != STATUS_BUFFER_TOO_SMALL) break;
        free( data );
        data = NULL;
    }
    if (ret) goto done;

    curr_data = data;
    for (i = 0; i < branch_count; ++i)
    {
        branch = *(int *)curr_data;
        curr_data += sizeof(int);
        if ((ret = save_registry_branch( &curr_data ))) goto done;

        SERVER_START_REQ( flush_key_done )
        {
            req->branch = branch;
            req->timestamp_counter = timestamp_counter;
            ret = wine_server_call( req );
        }
        SERVER_END_REQ;
        if (ret) goto done;
    }

done:
    free( data );
    NtReleaseMutant( mutex, NULL );
    NtClose( mutex );
    return ret;
}"""
assert old_ntflush in nrs, "NtFlushKey block not found in dlls/ntdll/unix/registry.c"
ntreg.write_text(nrs.replace(old_ntflush, new_ntflush, 1))

# 4. server/mach.c: native arm64 wineserver serving Rosetta 2 x86_64/i386 clients
mach = root / "server/mach.c"
ms = mach.read_text()
old_rosetta = """static int is_rosetta( void )
{"""
new_rosetta = """static int is_rosetta( void )
{
#ifdef WINESERVER_X86_64_CLIENTS
    return 1;
#endif"""
assert old_rosetta in ms, "is_rosetta() not found in server/mach.c"
ms = ms.replace(old_rosetta, new_rosetta, 1)

old_get_ctx = """void get_thread_context( struct thread *thread, struct context_data *context, unsigned int flags )
{
#if defined(__i386__) || defined(__x86_64__)"""
new_get_ctx = """void get_thread_context( struct thread *thread, struct context_data *context, unsigned int flags )
{
#if defined(WINESERVER_X86_64_CLIENTS) && !defined(__i386__) && !defined(__x86_64__)
    assert( flags == SERVER_CTX_DEBUG_REGISTERS );
    memset( &context->debug, 0, sizeof(context->debug) );
    context->flags |= SERVER_CTX_DEBUG_REGISTERS;
    return;
#elif defined(__i386__) || defined(__x86_64__)"""
assert old_get_ctx in ms, "get_thread_context not found in server/mach.c"
ms = ms.replace(old_get_ctx, new_get_ctx, 1)

old_set_ctx = """void set_thread_context( struct thread *thread, const struct context_data *context, unsigned int flags )
{
#if defined(__i386__) || defined(__x86_64__)"""
new_set_ctx = """void set_thread_context( struct thread *thread, const struct context_data *context, unsigned int flags )
{
#if defined(WINESERVER_X86_64_CLIENTS) && !defined(__i386__) && !defined(__x86_64__)
    assert( flags == SERVER_CTX_DEBUG_REGISTERS );
    set_error( STATUS_UNSUCCESSFUL );
    return;
#elif defined(__i386__) || defined(__x86_64__)"""
assert old_set_ctx in ms, "set_thread_context not found in server/mach.c"
ms = ms.replace(old_set_ctx, new_set_ctx, 1)
mach.write_text(ms)

# 5. dlls/ntdll/unix/loader.c: Sikarugir WINEDLLPATH_* prepend + launcher exclusion list
ldr = root / "dlls/ntdll/unix/loader.c"
ls = ldr.read_text()

old_set_dll = """static void set_dll_path(void)
{
    char *p, *path = getenv( "WINEDLLPATH" );
    int i, count = 0;

    if (path) for (p = path, count = 1; *p; p++) if (*p == ':') count++;

    dll_paths = malloc( (count + 2) * sizeof(*dll_paths) );
    count = 0;

    if (!build_dir) dll_paths[count++] = dll_dir;

    if (path)
    {
        path = strdup(path);
        for (p = strtok( path, ":" ); p; p = strtok( NULL, ":" )) dll_paths[count++] = strdup( p );
        free( path );
    }

    for (i = 0; i < count; i++) dll_path_maxlen = max( dll_path_maxlen, strlen(dll_paths[i]) );
    dll_paths[count] = NULL;
}"""
new_set_dll = """#ifdef __APPLE__
extern int *_NSGetArgc(void);
extern char ***_NSGetArgv(void);
#endif

static int is_sikarugir_excluded_launcher(void)
{
#ifdef __APPLE__
    static const char * const excluded[] =
    {
        "Battle.net.exe",
        "battlenet.overlay.runtime.exe",
        "BlizzardBrowser.exe",
        "BlizzardError.exe",
        "EACefSubProcess.exe",
        "EADesktop.exe",
        "Link2EA.exe",
        "EpicGamesLauncher.exe",
        "EpicWebHelper.exe",
        "EOSOverlayRenderer-Win32-Shipping.exe",
        "EOSOverlayRenderer-Win64-Shipping.exe",
        "GalaxyClient.exe",
        "GalaxyClient Helper.exe",
        "GOG Galaxy Notifications Renderer.exe",
        "Rockstar Games\\\\Launcher\\\\Launcher.exe",
        "Rockstar Games/Launcher/Launcher.exe",
        "Rockstar Games\\\\Social Club\\\\SocialClubHelper.exe",
        "Rockstar Games/Social Club/SocialClubHelper.exe",
        "steamwebhelper.exe",
        "gameoverlayui.exe",
        "gameoverlayui64.exe",
        "UbisoftConnect.exe",
        "UplayWebCore.exe",
        "UpcElevationService.exe",
    };
    int argc = *_NSGetArgc();
    char **argv = *_NSGetArgv();
    size_t i;

    if (argc < 2 || !argv || !argv[1]) return 0;
    for (i = 0; i < ARRAY_SIZE(excluded); i++)
    {
        if (strstr( argv[1], excluded[i] ))
        {
            if (!getenv( "SIKARUGIR_KEEP_METAL_HUD" )) unsetenv( "MTL_HUD_ENABLED" );
            return 1;
        }
    }
#endif
    return 0;
}

static int is_d2r_exe(void)
{
#ifdef __APPLE__
    int argc = *_NSGetArgc();
    char **argv = *_NSGetArgv();
    return (argc >= 2 && argv && argv[1] && strstr( argv[1], "D2R.exe" ) != NULL);
#else
    return 0;
#endif
}

static int count_colon_paths( const char *s )
{
    int c = 0;
    const char *p;
    if (s && *s) for (p = s, c = 1; *p; p++) if (*p == ':') c++;
    return c;
}

static int append_colon_paths( const char **dst, int count, const char *s )
{
    char *copy, *p;
    if (!s || !*s) return count;
    copy = strdup( s );
    for (p = strtok( copy, ":" ); p; p = strtok( NULL, ":" )) dst[count++] = strdup( p );
    free( copy );
    return count;
}

static void set_dll_path(void)
{
    const char *path = getenv( "WINEDLLPATH" );
    const char *d3dmetal = getenv( "WINEDLLPATH_D3DMETAL" );
    const char *cncd = getenv( "WINEDLLPATH_CNCD" );
    const char *d9vk = getenv( "WINEDLLPATH_D9VK" );
    const char *dxvk = getenv( "WINEDLLPATH_DXVK" );
    const char *dxmt = getenv( "WINEDLLPATH_DXMT" );
    int launcher = is_sikarugir_excluded_launcher();
    int d2r = is_d2r_exe();
    int i, total = count_colon_paths( path )
                 + count_colon_paths( d3dmetal )
                 + count_colon_paths( cncd )
                 + count_colon_paths( d9vk )
                 + count_colon_paths( dxvk )
                 + count_colon_paths( dxmt );

    dll_paths = malloc( (total + 2) * sizeof(*dll_paths) );
    total = 0;

    if (!launcher && (!d2r || getenv( "SIKARUGIR_D2R_FORCE_VKD3D" ) == NULL))
        total = append_colon_paths( dll_paths, total, d3dmetal );
    total = append_colon_paths( dll_paths, total, cncd );
    if (!launcher)
        total = append_colon_paths( dll_paths, total, d9vk );
    if (!launcher && !d2r)
        total = append_colon_paths( dll_paths, total, dxvk );
    if (!launcher && !d2r)
        total = append_colon_paths( dll_paths, total, dxmt );

    if (!build_dir) dll_paths[total++] = dll_dir;

    total = append_colon_paths( dll_paths, total, path );

    for (i = 0; i < total; i++) dll_path_maxlen = max( dll_path_maxlen, strlen(dll_paths[i]) );
    dll_paths[total] = NULL;
}"""
assert old_set_dll in ls, "set_dll_path not found in dlls/ntdll/unix/loader.c"
ls = ls.replace(old_set_dll, new_set_dll, 1)

# Remove CrossOver-only __wine_rpc_NtReadFile (CW HACK 14391), winetemp hardlink (CW HACK 22144),
# and cxcompatdb.so dlopen (CW Hack 24067) so ntdll.dll/.so match Sikarugir Wine 11.0 1:1
assert "extern typeof(NtReadFile) __wine_rpc_NtReadFile;\n" in ls
ls = ls.replace("extern typeof(NtReadFile) __wine_rpc_NtReadFile;\n", "", 1)
assert 'replace_wineloader_path_with_link( &(argv[0]), image_path );' in ls
ls = ls.replace('replace_wineloader_path_with_link( &(argv[0]), image_path );', '(void)image_path;', 1)
assert 'if (getenv("WINEDLLPATH"))\n        replace_wineloader_path_with_link( &(argv[1]), image_path );' in ls
ls = ls.replace('if (getenv("WINEDLLPATH"))\n        replace_wineloader_path_with_link( &(argv[1]), image_path );', '(void)image_path;', 1)
old_cxcompat = """    /* CW Hack 24067 */
    {
        void *cxcompatdb = NULL;
        char *name = NULL;

        asprintf( &name, "%s/cxcompatdb.so", ntdll_dir );
        if (name)
        {
            cxcompatdb = dlopen( name, RTLD_LOCAL | RTLD_LAZY );
            if (!cxcompatdb)
                WARN( "error loading cxcompatdb.so: %s\\n", dlerror() );
            free(name);
        }
    }"""
assert old_cxcompat in ls, "cxcompatdb block not found in dlls/ntdll/unix/loader.c"
ls = ls.replace(old_cxcompat, "", 1)
ldr.write_text(ls)

# Remove __wine_rpc_NtReadFile from ntdll.spec, ntsyscalls.h, and unix/file.c
spec_p = root / "dlls/ntdll/ntdll.spec"
spec_s = spec_p.read_text()
assert "__wine_rpc_NtReadFile" in spec_s
spec_p.write_text("\n".join(l for l in spec_s.splitlines() if "__wine_rpc_NtReadFile" not in l) + "\n")

ntsys_p = root / "dlls/ntdll/ntsyscalls.h"
ntsys_s = ntsys_p.read_text()
assert "__wine_rpc_NtReadFile" in ntsys_s
ntsys_s = re.sub(r" \\\n\s*SYSCALL_ENTRY\(\s*0x[0-9a-fA-F]+,\s*__wine_rpc_NtReadFile,\s*\d+\s*\)", "", ntsys_s)
assert "__wine_rpc_NtReadFile" not in ntsys_s
ntsys_p.write_text(ntsys_s)

ufile_p = root / "dlls/ntdll/unix/file.c"
ufile_s = ufile_p.read_text()
old_rpc_read = """/* CW HACK 14391 */
NTSTATUS WINAPI __wine_rpc_NtReadFile( HANDLE handle, HANDLE event, PIO_APC_ROUTINE apc, void *apc_user,
                                IO_STATUS_BLOCK *io, void *buffer, ULONG length,
                                LARGE_INTEGER *offset, ULONG *key )
{
    return NtReadFile( handle, event, apc, apc_user, io, buffer, length, offset, key );
}"""
assert old_rpc_read in ufile_s, "__wine_rpc_NtReadFile not found in dlls/ntdll/unix/file.c"
ufile_p.write_text(ufile_s.replace(old_rpc_read, "", 1))

# 6. server/mapping.c: allow 4 KB Rosetta 2 view alignment inside 16 KB native arm64 wineserver
map_p = root / "server/mapping.c"
map_s = map_p.read_text()
old_view_align = """static int is_valid_view_addr( struct process *process, client_ptr_t addr, mem_size_t size )
{
    struct memory_view *view;

    if (!size) return 0;
    if (addr & host_page_mask) return 0;"""
new_view_align = """static int is_valid_view_addr( struct process *process, client_ptr_t addr, mem_size_t size )
{
    struct memory_view *view;

    if (!size) return 0;
#ifdef WINESERVER_X86_64_CLIENTS
    if (addr & page_mask) return 0;
#else
    if (addr & host_page_mask) return 0;
#endif"""
assert old_view_align in map_s, "is_valid_view_addr not found in server/mapping.c"
map_p.write_text(map_s.replace(old_view_align, new_view_align, 1))

# 7. dlls/ntdll/unix/darwin_zext.c: zero-extend <32-bit (BOOLEAN/USHORT/ATOM/LANGID) ms_abi syscall args
# Apple Clang's Darwin x86_64 ABI assumes callers zero-extend <32-bit integer parameters to 32 bits,
# whereas Windows x64 ms_abi callers (e.g. kernelbase!GetLogicalDrives -> NtQueryDirectoryObject) only
# write the low 8/16 bits of registers or stack slots and __wine_syscall_dispatcher copies raw 64-bit slots.
syscall_map = {}
for line in spec_p.read_text().splitlines():
    if "-syscall" in line and not line.strip().startswith("#") and not re.match(r"^\s*@\s+stub\b", line):
        m = re.match(r"^\s*@\s+\w+\s+(?:-\S+\s+)*(\w+)\s*\(([^)]*)\)", line)
        assert m, f"unparsed -syscall line: {line}"
        syscall_map[m.group(1)] = [x for x in m.group(2).split() if x]

narrow_8 = {"BOOLEAN", "BYTE", "UCHAR", "CHAR", "CCHAR"}
narrow_16 = {"USHORT", "SHORT", "WORD", "WCHAR", "ATOM", "LANGID", "RTL_ATOM"}
def_pat = re.compile(
    r"^([A-Za-z_]\w*)\s+WINAPI\s+(?:(GPT_IMPORT)\s*\(\s*(\w+)\s*\)|(\w+))\s*\(([^)]*)\)\s*\n\{",
    re.M,
)

zext_lines = [
    "/* Auto-generated ms_abi -> Darwin sysv_abi narrow integer zero-extension wrappers */",
    "#if 0",
    "#pragma makedep unix",
    "#endif",
    "",
    "typedef unsigned long ULONG_PTR;",
    "typedef unsigned int UINT32;",
    "typedef unsigned short UINT16;",
    "typedef unsigned char UINT8;",
    "",
]
matched_syscalls = set()
wrapped_count = 0

for cfile in sorted((root / "dlls/ntdll/unix").glob("*.c")):
    cs = cfile.read_text()
    edits = []
    for m in def_pat.finditer(cs):
        ret_t = m.group(1)
        is_gpt = m.group(2) is not None
        name = m.group(3) if is_gpt else m.group(4)
        if name not in syscall_map:
            continue
        matched_syscalls.add(name)
        sargs = syscall_map[name]
        params_str = m.group(5)
        params = [p.strip() for p in params_str.split(",") if p.strip() and p.strip() != "void"]
        assert len(params) == len(sargs), f"{name}: {len(params)} C params vs {len(sargs)} spec args"
        arg_types = []
        has_narrow = False
        for p in params:
            if "*" in p or "[" in p:
                arg_types.append("ULONG_PTR")
            else:
                toks = re.findall(r"\b[A-Za-z_]\w*\b", p)
                ttoks = set(toks[:-1]) if len(toks) >= 2 else set(toks)
                if ttoks & narrow_8:
                    arg_types.append("UINT8")
                    has_narrow = True
                elif ttoks & narrow_16:
                    arg_types.append("UINT16")
                    has_narrow = True
                else:
                    arg_types.append("ULONG_PTR")
        if not has_narrow:
            continue
        assert ret_t == "NTSTATUS", f"unexpected return type {ret_t} for {name}"
        wrapped_count += 1
        if is_gpt:
            repl = f"{ret_t} WINAPI GPT_IMPORT({name})( {params_str} );\n{ret_t} WINAPI __zext_impl_{name}( {params_str} )\n{{"
            pub_sym = f"sysv_{name}"
        else:
            repl = f"{ret_t} WINAPI __zext_impl_{name}( {params_str} )\n{{"
            pub_sym = name
        edits.append((m.start(), m.end(), repl))

        proto_args = ", ".join(arg_types)
        wrap_params = ", ".join(f"ULONG_PTR a{i}" for i in range(len(arg_types)))
        call_args = ", ".join(f"({t})a{i}" if t != "ULONG_PTR" else f"a{i}" for i, t in enumerate(arg_types))
        zext_lines.append(f"extern UINT32 __zext_impl_{name}({proto_args});")
        if is_gpt:
            zext_lines.append("#if defined(__APPLE__) && defined(__x86_64__)")
            zext_lines.append(f"UINT32 {pub_sym}({wrap_params}) {{ return __zext_impl_{name}({call_args}); }}")
            zext_lines.append("#else")
            zext_lines.append(f"__attribute__((visibility(\"default\"))) UINT32 {name}({wrap_params}) {{ return __zext_impl_{name}({call_args}); }}")
            zext_lines.append("#endif")
        else:
            zext_lines.append(f"__attribute__((visibility(\"default\"))) UINT32 {pub_sym}({wrap_params}) {{ return __zext_impl_{name}({call_args}); }}")
        zext_lines.append("")

    if edits:
        for s_idx, e_idx, repl in reversed(edits):
            cs = cs[:s_idx] + repl + cs[e_idx:]
        cfile.write_text(cs)

assert matched_syscalls == set(syscall_map), f"unmatched syscalls: {sorted(set(syscall_map) - matched_syscalls)}"
assert wrapped_count >= 35, f"unexpectedly few wrapped syscalls: {wrapped_count}"
(root / "dlls/ntdll/unix/darwin_zext.c").write_text("\n".join(zext_lines) + "\n")

mk_p = root / "dlls/ntdll/Makefile.in"
mk_s = mk_p.read_text()
assert "\tunix/msync.c \\\n" in mk_s
mk_p.write_text(mk_s.replace("\tunix/msync.c \\\n", "\tunix/darwin_zext.c \\\n\tunix/msync.c \\\n", 1))
print(f"  generated darwin_zext.c for {wrapped_count}/{len(syscall_map)} narrow-arg syscalls")

# 8. dlls/ntdll/sync.c: provide InterlockedCompareExchangeAcquire on Wine 11.0 winnt.h
sync_c = root / "dlls/ntdll/sync.c"
ss = sync_c.read_text()
old_spin = "static FORCEINLINE void yield_processor(void)"
new_spin = """#ifndef InterlockedCompareExchangeAcquire
static FORCEINLINE LONG InterlockedCompareExchangeAcquire( LONG volatile *dest, LONG xchg, LONG compare )
{
    __atomic_compare_exchange_n( dest, &compare, xchg, 0, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED );
    return compare;
}
#endif

static FORCEINLINE void yield_processor(void)"""
assert old_spin in ss, "yield_processor not found in dlls/ntdll/sync.c"
sync_c.write_text(ss.replace(old_spin, new_spin, 1))

# 9. Strip CrossOver-only CW Hack 22310 from win32u/gdi_driver.h so user_driver_funcs matches Sikarugir winemac.so (0x4b8)
gdi_h = root / "include/wine/gdi_driver.h"
gdi_s = gdi_h.read_text()
old_gdi_22310 = """    /* application user model ID support */
    /* CW Hack 22310 */
    NTSTATUS (*pSetCurrentProcessExplicitAppUserModelID)(LPCWSTR);
    NTSTATUS (*pGetCurrentProcessExplicitAppUserModelID)(LPWSTR,INT);"""
assert old_gdi_22310 in gdi_s, "CW Hack 22310 not found in include/wine/gdi_driver.h"
gdi_h.write_text(gdi_s.replace(old_gdi_22310 + "\n", "", 1))

w32u_spec = root / "dlls/win32u/win32u.spec"
w32u_spec_s = w32u_spec.read_text()
assert "__wine_get_current_process_explicit_app_user_model_id" in w32u_spec_s
w32u_spec.write_text("\n".join(
    l for l in w32u_spec_s.splitlines()
    if "explicit_app_user_model_id" not in l and "CW Hack 22310" not in l
) + "\n")

w32u_sys = root / "dlls/win32u/win32syscalls.h"
w32u_sys_s = w32u_sys.read_text()
w32u_sys_s, n_w32sys = re.subn(
    r" \\\n\s*SYSCALL_ENTRY\(\s*0x1604,\s*__wine_get_current_process_explicit_app_user_model_id,\s*\d+\s*\) \\\n\s*SYSCALL_ENTRY\(\s*0x1605,\s*__wine_set_current_process_explicit_app_user_model_id,\s*\d+\s*\)",
    "",
    w32u_sys_s,
)
assert n_w32sys == 2, f"expected 2 CW Hack 22310 blocks in win32syscalls.h, got {n_w32sys}"
w32u_sys.write_text(w32u_sys_s)

sysp_c = root / "dlls/win32u/sysparams.c"
sysp_s = sysp_c.read_text()
old_sysp_22310 = """NTSTATUS WINAPI __wine_get_current_process_explicit_app_user_model_id( WCHAR *buffer, INT size )
{
    /* CW Hack 22310 */
    return user_driver->pGetCurrentProcessExplicitAppUserModelID( buffer, size );
}

NTSTATUS WINAPI __wine_set_current_process_explicit_app_user_model_id( const WCHAR *aumid )
{
    /* CW Hack 22310 */
    return user_driver->pSetCurrentProcessExplicitAppUserModelID( aumid );
}
"""
assert old_sysp_22310 in sysp_s
sysp_c.write_text(sysp_s.replace(old_sysp_22310, "", 1))

w32u_main = root / "dlls/win32u/main.c"
w32u_main_s = w32u_main.read_text()
old_main_22310 = """NTSTATUS SYSCALL_API __wine_get_current_process_explicit_app_user_model_id( WCHAR *buffer, INT size )
{
    SYSCALL_FUNC( __wine_get_current_process_explicit_app_user_model_id );
}

NTSTATUS SYSCALL_API __wine_set_current_process_explicit_app_user_model_id( const WCHAR *aumid )
{
    SYSCALL_FUNC( __wine_set_current_process_explicit_app_user_model_id );
}
"""
assert old_main_22310 in w32u_main_s
w32u_main.write_text(w32u_main_s.replace(old_main_22310, "", 1))

drv_c = root / "dlls/win32u/driver.c"
drv_s = drv_c.read_text()
for snippet in (
    "static NTSTATUS nulldrv_SetCurrentProcessExplicitAppUserModelID( LPCWSTR aumid )\n{\n    return E_NOTIMPL;\n}\n\nstatic NTSTATUS nulldrv_GetCurrentProcessExplicitAppUserModelID( LPWSTR buffer, INT size )\n{\n    return E_NOTIMPL;\n}\n",
    "static NTSTATUS loaderdrv_SetCurrentProcessExplicitAppUserModelID( LPCWSTR aumid )\n{\n    return load_driver()->pSetCurrentProcessExplicitAppUserModelID( aumid );\n}\n\nstatic NTSTATUS loaderdrv_GetCurrentProcessExplicitAppUserModelID( LPWSTR buffer, INT size )\n{\n    return load_driver()->pGetCurrentProcessExplicitAppUserModelID( buffer, size );\n}\n",
    "    /* application user model ID support */\n    /* CW Hack 22310 */\n    loaderdrv_SetCurrentProcessExplicitAppUserModelID,\n    loaderdrv_GetCurrentProcessExplicitAppUserModelID,\n",
    "    SET_USER_FUNC(SetCurrentProcessExplicitAppUserModelID);\n    SET_USER_FUNC(GetCurrentProcessExplicitAppUserModelID);\n",
):
    assert snippet in drv_s, f"CW Hack 22310 snippet missing in driver.c: {snippet[:60]}"
    drv_s = drv_s.replace(snippet, "", 1)
drv_c.write_text(drv_s)

# 10. dlls/win32u/darwin_zext.c: zero-extend <32-bit ms_abi syscall args + assert GDI driver vtable ABI
w32u_map = {}
for line in w32u_spec.read_text().splitlines():
    if "-syscall" in line and not line.strip().startswith("#") and not re.match(r"^\s*@\s+stub\b", line):
        m = re.match(r"^\s*@\s+\w+\s+(?:-\S+\s+)*(\w+)\s*\(([^)]*)\)", line)
        assert m, f"unparsed win32u -syscall line: {line}"
        w32u_map[m.group(1)] = [x for x in m.group(2).split() if x]

w32u_pat = re.compile(
    r"^([A-Za-z_][\w\s\*]*?)\s+WINAPI\s+(\w+)\s*\(([^)]*)\)\s*\n\{",
    re.M,
)
w32u_zlines = [
    "/* Auto-generated win32u ms_abi -> Darwin sysv_abi narrow integer zero-extension wrappers */",
    "#if 0",
    "#pragma makedep unix",
    "#endif",
    "",
    "typedef unsigned long ULONG_PTR;",
    "typedef unsigned int UINT32;",
    "typedef unsigned short UINT16;",
    "typedef unsigned char UINT8;",
    "",
]
w32u_wrapped = 0
ptr_rets = {"HPALETTE", "HANDLE", "HWND", "HDC", "HGDIOBJ", "HBITMAP", "HBRUSH", "HRGN", "HICON", "HCURSOR", "HMENU", "ULONG_PTR", "LONG_PTR", "LRESULT", "INT_PTR", "UINT_PTR"}
u16_rets = {"WORD", "USHORT", "SHORT", "ATOM"}
narrow_16_w32u = narrow_16 | {"COLOR16"}

for cfile in sorted((root / "dlls/win32u").glob("*.c")):
    if cfile.name == "main.c":
        continue
    cs = cfile.read_text()
    edits = []
    for m in w32u_pat.finditer(cs):
        ret_t = m.group(1).strip()
        name = m.group(2)
        if name not in w32u_map:
            continue
        sargs = w32u_map[name]
        params_str = m.group(3)
        params = [p.strip() for p in params_str.split(",") if p.strip() and p.strip() != "void"]
        assert len(params) == len(sargs), f"win32u {name}: {len(params)} C params vs {len(sargs)} spec args"
        arg_types = []
        has_narrow = False
        for p in params:
            if "*" in p or "[" in p:
                arg_types.append("ULONG_PTR")
            else:
                toks = re.findall(r"\b[A-Za-z_]\w*\b", p)
                ttoks = set(toks[:-1]) if len(toks) >= 2 else set(toks)
                if ttoks & narrow_8:
                    arg_types.append("UINT8")
                    has_narrow = True
                elif ttoks & narrow_16_w32u:
                    arg_types.append("UINT16")
                    has_narrow = True
                else:
                    arg_types.append("ULONG_PTR")
        if not has_narrow:
            continue
        if "*" in ret_t or ret_t in ptr_rets:
            zret = "ULONG_PTR"
        elif ret_t in u16_rets:
            zret = "UINT16"
        else:
            zret = "UINT32"
        w32u_wrapped += 1
        edits.append((m.start(), m.end(), f"{ret_t} WINAPI __w32u_zext_impl_{name}( {params_str} )\n{{"))
        proto_args = ", ".join(arg_types)
        wrap_params = ", ".join(f"ULONG_PTR a{i}" for i in range(len(arg_types)))
        call_args = ", ".join(f"({t})a{i}" if t != "ULONG_PTR" else f"a{i}" for i, t in enumerate(arg_types))
        w32u_zlines.append(f"extern {zret} __w32u_zext_impl_{name}({proto_args});")
        w32u_zlines.append(f"__attribute__((visibility(\"default\"))) {zret} {name}({wrap_params}) {{ return __w32u_zext_impl_{name}({call_args}); }}")
        w32u_zlines.append("")
    if edits:
        for s_idx, e_idx, repl in reversed(edits):
            cs = cs[:s_idx] + repl + cs[e_idx:]
        cfile.write_text(cs)

assert w32u_wrapped >= 8, f"unexpectedly few wrapped win32u syscalls: {w32u_wrapped}"
(root / "dlls/win32u/darwin_zext.c").write_text("\n".join(w32u_zlines) + "\n")
w32u_mk = root / "dlls/win32u/Makefile.in"
w32u_mks = w32u_mk.read_text()
assert "\tdc.c \\\n" in w32u_mks
w32u_mk.write_text(w32u_mks.replace("\tdc.c \\\n", "\tdarwin_zext.c \\\n\tdc.c \\\n", 1))

drv_c = root / "dlls/win32u/driver.c"
drv_c.write_text(drv_c.read_text() + "\n#ifdef __x86_64__\nC_ASSERT( WINE_GDI_DRIVER_VERSION == 108 );\nC_ASSERT( sizeof(struct user_driver_funcs) == 0x4b8 );\n#endif\n")
print(f"  generated win32u/darwin_zext.c for {w32u_wrapped}/{len(w32u_map)} narrow-arg syscalls")
PY

echo "[build-cx26-opt] Regenerating server protocol headers (SERVER_PROTOCOL_VERSION=931, 307 opcodes)..."
(
    cd "$TMPDIR_WORK/wine-src"
    ./tools/make_requests
    python3 - << 'PY'
import re
from pathlib import Path

p = Path("include/wine/server_protocol.h")
s = p.read_text()
reqs = re.findall(r"^\s*REQ_(\w+)", s.split("enum request")[1].split("};")[0], flags=re.M)
reqs = [r for r in reqs if r != "NB_REQUESTS"]
assert len(reqs) == 307, f"expected 307 requests, got {len(reqs)}"
assert reqs[89] == "flush_key" and reqs[90] == "flush_key_done", f"unexpected opcodes 89/90: {reqs[89:92]}"
s_new, n = re.subn(r"#define SERVER_PROTOCOL_VERSION \d+", "#define SERVER_PROTOCOL_VERSION 931", s)
assert n == 1, "failed to update SERVER_PROTOCOL_VERSION"
p.write_text(s_new)
print(f"  verified REQ_NB_REQUESTS={len(reqs)}, SERVER_PROTOCOL_VERSION=931")
PY
)

export PATH="/opt/homebrew/opt/bison/bin:/opt/homebrew/opt/flex/bin:/opt/homebrew/bin:$PATH"
NCPU="$(sysctl -n hw.ncpu)"
COMMON_DISABLE=(
    --without-inotify
    --without-x
    --without-freetype
    --without-vulkan
    --without-opengl
    --without-opencl
    --without-gstreamer
    --without-pcsclite
    --without-cups
    --without-dbus
    --without-sane
    --without-v4l2
    --without-gphoto
    --without-usb
    --without-krb5
    --without-gssapi
    --without-pcap
    --without-netapi
    --without-pulse
    --without-alsa
    --without-oss
    --without-udev
    --without-wayland
    --without-sdl
    --without-capi
    --disable-win16
    --disable-tests
)

echo "[build-cx26-opt] Building native Apple Silicon (arm64) host tools & server/wineserver..."
mkdir -p "$TMPDIR_WORK/build-arm64"
(
    cd "$TMPDIR_WORK/build-arm64"
    if [[ ! -f Makefile ]]; then
        CC="xcrun clang" \
        CXX="xcrun clang++" \
        CFLAGS="-O3 -arch arm64 -mmacosx-version-min=15.0 -DWINESERVER_X86_64_CLIENTS=1 -DIS_WOW64_BUILD=1" \
        LDFLAGS="-arch arm64 -mmacosx-version-min=15.0" \
        ../wine-src/configure \
            --enable-archs=x86_64 \
            "${COMMON_DISABLE[@]}"
    fi

    make -j"$NCPU" \
        BISON=/opt/homebrew/opt/bison/bin/bison \
        FLEX=/opt/homebrew/opt/flex/bin/flex \
        __tooldeps__ \
        nls/all \
        server/wineserver
)

X86_DISABLE=(
    --without-inotify
    --without-x
    --without-fontconfig
    --without-opengl
    --without-opencl
    --without-gstreamer
    --without-pcsclite
    --without-cups
    --without-dbus
    --without-sane
    --without-v4l2
    --without-gphoto
    --without-usb
    --without-krb5
    --without-gssapi
    --without-pcap
    --without-netapi
    --without-pulse
    --without-alsa
    --without-oss
    --without-udev
    --without-wayland
    --without-sdl
    --without-capi
    --disable-win16
    --disable-tests
)

echo "[build-cx26-opt] Building x86_64 loader/wine, ntdll, win32u, and kernelbase..."
mkdir -p "$TMPDIR_WORK/build-x86_64"
(
    cd "$TMPDIR_WORK/build-x86_64"
    if [[ ! -f Makefile ]]; then
        cross_compiling=yes \
        CC="xcrun clang -arch x86_64" \
        CXX="xcrun clang++ -arch x86_64" \
        CPPFLAGS="-I/opt/homebrew/include" \
        CFLAGS="-O3 -mmacosx-version-min=15.0" \
        LDFLAGS="-mmacosx-version-min=15.0" \
        CROSSCFLAGS="-O3" \
        FREETYPE_CFLAGS="-I/opt/homebrew/include/freetype2" \
        FREETYPE_LIBS=" " \
        ac_cv_lib_soname_freetype="libfreetype.6.dylib" \
        ac_cv_lib_soname_vulkan="libvulkan.1.dylib" \
        ../wine-src/configure \
            --build=aarch64-apple-darwin \
            --host=x86_64-apple-darwin \
            --with-wine-tools="$TMPDIR_WORK/build-arm64" \
            --enable-archs=i386,x86_64 \
            "${X86_DISABLE[@]}"
    else
        ./config.status
    fi

    make -j"$NCPU" \
        BISON=/opt/homebrew/opt/bison/bin/bison \
        FLEX=/opt/homebrew/opt/flex/bin/flex \
        loader/wine \
        dlls/ntdll/all \
        dlls/win32u/all \
        dlls/kernelbase/all
)

echo "[build-cx26-opt] Staging non-destructive overlay into $OUT_DIR..."
mkdir -p \
    "$OUT_DIR/bin" \
    "$OUT_DIR/lib/wine/x86_64-unix" \
    "$OUT_DIR/lib/wine/x86_64-windows" \
    "$OUT_DIR/lib/wine/i386-windows" \
    "$OUT_DIR/share"

cp -f "$TMPDIR_WORK/build-arm64/server/wineserver" "$OUT_DIR/bin/wineserver"
cp -f "$TMPDIR_WORK/build-x86_64/loader/wine" "$OUT_DIR/lib/wine/x86_64-unix/wine"
ln -sfn "../lib/wine/x86_64-unix/wine" "$OUT_DIR/bin/wine"

# Copy sibling x86_64-unix/*.so modules so LC_RPATH (@loader_path/) resolves to overlay ntdll.so & win32u.so
for so in "$SIKARUGIR_WINE/lib/wine/x86_64-unix"/*.so; do
    case "$(basename "$so")" in
        ntdll.so|win32u.so) continue ;;
    esac
    cp -f "$so" "$OUT_DIR/lib/wine/x86_64-unix/"
done

NTDLL_SO_SRC="$TMPDIR_WORK/build-x86_64/dlls/ntdll/x86_64-unix/ntdll.so"
[[ -f "$NTDLL_SO_SRC" ]] || NTDLL_SO_SRC="$TMPDIR_WORK/build-x86_64/dlls/ntdll/ntdll.so"
WIN32U_SO_SRC="$TMPDIR_WORK/build-x86_64/dlls/win32u/x86_64-unix/win32u.so"
[[ -f "$WIN32U_SO_SRC" ]] || WIN32U_SO_SRC="$TMPDIR_WORK/build-x86_64/dlls/win32u/win32u.so"

cp -f "$NTDLL_SO_SRC" "$OUT_DIR/lib/wine/x86_64-unix/ntdll.so"
cp -f "$WIN32U_SO_SRC" "$OUT_DIR/lib/wine/x86_64-unix/win32u.so"
for mod in ntdll win32u kernelbase; do
    cp -f "$TMPDIR_WORK/build-x86_64/dlls/$mod/x86_64-windows/$mod.dll" "$OUT_DIR/lib/wine/x86_64-windows/$mod.dll"
    cp -f "$TMPDIR_WORK/build-x86_64/dlls/$mod/i386-windows/$mod.dll" "$OUT_DIR/lib/wine/i386-windows/$mod.dll"
done

ln -sfn "$SIKARUGIR_WINE/share/wine" "$OUT_DIR/share/wine"
python3 - "$SIKARUGIR_WINE/lib/wine" "$OUT_DIR/lib/wine" << 'PY'
import os, sys
from pathlib import Path

src_root = Path(sys.argv[1])
dst_root = Path(sys.argv[2])
overlay_dlls = {"ntdll.dll", "win32u.dll", "kernelbase.dll"}
linked = 0
for arch_dir in ("x86_64-windows", "i386-windows"):
    sdir = src_root / arch_dir
    ddir = dst_root / arch_dir
    if not sdir.is_dir():
        continue
    for entry in sdir.iterdir():
        if entry.name.lower() in overlay_dlls:
            continue
        target = ddir / entry.name
        if target.is_symlink() or target.exists():
            target.unlink()
        os.symlink(entry, target)
        linked += 1
print(f"  symlinked {linked} builtin PE modules into overlay dll_dir")
PY

codesign --force --sign - --timestamp=none "$OUT_DIR/bin/wineserver"
codesign --force --sign - --timestamp=none "$OUT_DIR/lib/wine/x86_64-unix/wine"
codesign --force --sign - --timestamp=none "$OUT_DIR/lib/wine/x86_64-unix/ntdll.so"
codesign --force --sign - --timestamp=none "$OUT_DIR/lib/wine/x86_64-unix/win32u.so"

echo "[build-cx26-opt] Verifying ntdll.so & win32u.so symbol ABI and portability against Sikarugir..."
python3 - "$SIKARUGIR_WINE/lib/wine/x86_64-unix" "$OUT_DIR/lib/wine/x86_64-unix" << 'PY'
import subprocess, sys
from pathlib import Path

sik_unix = Path(sys.argv[1])
out_unix = Path(sys.argv[2])

for target_so in ("ntdll.so", "win32u.so"):
    old_exports = {p[2] for l in subprocess.check_output(["nm", "-gU", str(sik_unix / target_so)], text=True).splitlines() if len(p := l.split()) >= 3}
    new_exports = {p[2] for l in subprocess.check_output(["nm", "-gU", str(out_unix / target_so)], text=True).splitlines() if len(p := l.split()) >= 3}
    missing = set()
    for so in sorted(sik_unix.glob("*.so")):
        if so.name in ("ntdll.so", "win32u.so"):
            continue
        for l in subprocess.check_output(["nm", "-u", str(so)], text=True).splitlines():
            sym = l.strip().split()[-1]
            if sym in old_exports and sym not in new_exports:
                missing.add((so.name, sym))
    assert not missing, f"Missing {target_so} symbols required by Sikarugir .so modules: {sorted(missing)}"
    otool_out = subprocess.check_output(["otool", "-L", str(out_unix / target_so)], text=True)
    assert "/opt/homebrew" not in otool_out and "/Users/" not in "\n".join(otool_out.splitlines()[1:]), f"Non-portable link in {target_so}:\n{otool_out}"
    print(f"  ABI check PASSED ({target_so}): {len(new_exports)} exports cover 100% of Sikarugir Unix .so imports")

w32u_strs = subprocess.check_output(["strings", str(out_unix / "win32u.so")], text=True)
for soname in ("libfreetype.6.dylib", "libvulkan.1.dylib"):
    assert soname in w32u_strs, f"Missing runtime dlopen SONAME {soname} in win32u.so"
print("  SONAME check PASSED (win32u.so): libfreetype.6.dylib & libvulkan.1.dylib present")
PY

file "$OUT_DIR/bin/wineserver" \
     "$OUT_DIR/lib/wine/x86_64-unix/wine" \
     "$OUT_DIR/lib/wine/x86_64-unix/ntdll.so" \
     "$OUT_DIR/lib/wine/x86_64-unix/win32u.so" \
     "$OUT_DIR/lib/wine/x86_64-windows/ntdll.dll" \
     "$OUT_DIR/lib/wine/x86_64-windows/win32u.dll" \
     "$OUT_DIR/lib/wine/x86_64-windows/kernelbase.dll"
"$OUT_DIR/bin/wineserver" --version
echo "[build-cx26-opt] Successfully staged CX26 performance overlay -> $OUT_DIR"
